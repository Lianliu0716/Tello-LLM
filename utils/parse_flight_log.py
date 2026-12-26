"""
Turn a main.py terminal log into a CSV table: one row per drone step.

Usage:
    python utils/parse_flight_log.py result/flight_XXXX.log            # writes result/flight_XXXX.csv
    python utils/parse_flight_log.py result/flight_XXXX.log out.csv

Save the terminal output of a session to a .log file first (copy and paste is fine).

Columns
    trial            command number in this log
    start_time       when the command was sent to Gemini (Gemini reply time minus latency),
                     or when a direct command (window key / typed) finished
    input            voice / window key / typed
    my_command       left empty: fill in what you actually said, to compare with heard_text
    audio_s, audio_kb  length and size of the voice recording
    gemini_latency_s time Gemini took to answer
    heard_text       what Gemini heard ([Voice -> Text])
    gemini_reply     Gemini's text answer when it called no tool
    generated_cmd    the steps Gemini planned
    step             step number inside the command
    tool_call        tool and arguments Gemini chose
    drone_command    SDK command actually sent to the drone
    drone_response   the drone's reply ('ok' = done)
    step_result      result message from the program
    step_time_s      time for this step, from sending it until the drone finished
    step_ok          yes if the drone answered ok / the step succeeded
    trial_total_s    from sending to Gemini until the last step finished
    trial_status     all steps ok / step failed / no tool call (Gemini did not act)
    notes            extra lines such as the front-sensor check
"""
import csv
import os
import re
import sys
from datetime import datetime

TS = r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})"
ANSI = re.compile(r"\x1b\[[0-9;]*m")

PATTERNS = {
    "captured": re.compile(r"\[Voice\] Captured ([\d.]+)s \((\d+) KB\)"),
    "window": re.compile(r"\[Window\] (\S+)"),
    "typed": re.compile(r"^>>> Command \(.*?\): (.+)$"),
    "latency": re.compile(TS + r" - \w+ - Gemini \((.*?)\) latency: ([\d.]+)s"),
    "heard": re.compile(r"\[Voice -> Text\] (.*)"),
    "reply": re.compile(r"\[LLM\] (.*)"),
    "generated": re.compile(r"\[Generated Cmd\] (.*)"),
    "call": re.compile(TS + r" - \w+ - LLM calling tool: `(\w+)` with args: (.*)"),
    "send": re.compile(r"Send command: '(.*)'"),
    "response": re.compile(r"Response .*?: '(.*)'"),
    "tool_result": re.compile(TS + r" - \w+ - Tool result: (.*)"),
    "direct_result": re.compile(TS + r" - \w+ - Direct command result: (.*)"),
    "note": re.compile(TS + r" - \w+ - (Front distance sensor: .*|Skipped .*|Error.*)"),
}

FAIL_WORDS = ("failed", "refused", "error", "skipped")


def ts(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S,%f")


def parse(lines):
    trials = []
    trial = None
    step = None

    def new_trial(kind):
        nonlocal trial, step
        trial = {"input": kind, "steps": [], "notes": []}
        trials.append(trial)
        step = None
        return trial

    for raw in lines:
        line = ANSI.sub("", raw.rstrip("\n"))

        m = PATTERNS["captured"].search(line)
        if m:
            t = new_trial("voice")
            t["audio_s"], t["audio_kb"] = float(m.group(1)), int(m.group(2))
            continue
        m = PATTERNS["window"].search(line)
        if m:
            if m.group(1) != "quit":
                new_trial(f"window key '{m.group(1)}'")
                step = {"tool_call": f"direct: {m.group(1)}"}
                trial["steps"].append(step)
            continue
        m = PATTERNS["typed"].match(line)
        if m and not line.endswith("stopping program...") and "[Window]" not in line:
            new_trial("typed")
            trial["typed_text"] = m.group(1).strip()
            continue
        m = PATTERNS["latency"].search(line)
        if m:
            # A log pasted from the middle of a session may start without its "Captured" line.
            if trial is None or "latency" in trial:
                new_trial("voice")
            trial["latency"] = float(m.group(3))
            trial["model"] = m.group(2)
            trial["reply_time"] = ts(m.group(1))
            continue
        if trial is None:
            continue

        for key in ("heard", "reply", "generated"):
            m = PATTERNS[key].search(line)
            if m:
                trial[key] = m.group(1).strip()
                break
        else:
            m = PATTERNS["call"].search(line)
            if m:
                step = {"start": ts(m.group(1)), "tool_call": f"{m.group(2)}({m.group(3)})"}
                trial["steps"].append(step)
                continue
            m = PATTERNS["note"].search(line)
            if m:
                trial["notes"].append(m.group(2))
                continue
            m = PATTERNS["send"].search(line)
            if m and step is not None:
                step["drone_command"] = m.group(1)
                continue
            m = PATTERNS["response"].search(line)
            if m and step is not None:
                step["drone_response"] = m.group(1)
                continue
            for key in ("tool_result", "direct_result"):
                m = PATTERNS[key].search(line)
                if m:
                    if step is None:
                        step = {"tool_call": "direct"}
                        trial["steps"].append(step)
                    step["end"] = ts(m.group(1))
                    step["result"] = m.group(2).strip()
                    step = None  # later drone lines (e.g. streamoff at exit) belong to no step
                    break
    return trials


def step_ok(step) -> bool:
    resp = step.get("drone_response")
    result = step.get("result", "").lower()
    if resp is not None and resp.lower() != "ok":
        return False
    return bool(result) and not any(w in result for w in FAIL_WORDS)


def to_rows(trials):
    rows = []
    for n, t in enumerate(trials, 1):
        sent = t["reply_time"] - _secs(t["latency"]) if "reply_time" in t else None
        ends = [s["end"] for s in t["steps"] if "end" in s]
        if not t["steps"]:
            status = "no tool call"
        elif all(step_ok(s) for s in t["steps"]):
            status = "all steps ok"
        else:
            status = "step failed"
        start = sent or (ends[0] if ends else None)
        base = {
            "trial": n,
            "start_time": start.strftime("%H:%M:%S.%f")[:-3] if start else "",
            "input": t["input"],
            "my_command": t.get("typed_text", ""),
            "audio_s": t.get("audio_s", ""),
            "audio_kb": t.get("audio_kb", ""),
            "gemini_latency_s": t.get("latency", ""),
            "heard_text": t.get("heard", ""),
            "gemini_reply": t.get("reply", ""),
            "generated_cmd": t.get("generated", ""),
            "trial_total_s": f"{(max(ends) - sent).total_seconds():.2f}" if sent and ends else "",
            "trial_status": status,
            "notes": " | ".join(t["notes"]),
        }
        if not t["steps"]:
            rows.append({**base, "step": "", "tool_call": "", "drone_command": "", "drone_response": "",
                         "step_result": "", "step_time_s": "", "step_ok": ""})
            continue
        for i, s in enumerate(t["steps"], 1):
            dur = ""
            if "start" in s and "end" in s:
                dur = f"{(s['end'] - s['start']).total_seconds():.2f}"
            rows.append({**base, "step": i, "tool_call": s.get("tool_call", ""),
                         "drone_command": s.get("drone_command", ""),
                         "drone_response": s.get("drone_response", ""),
                         "step_result": s.get("result", ""), "step_time_s": dur,
                         "step_ok": "yes" if step_ok(s) else "no"})
    return rows


def _secs(x: float):
    from datetime import timedelta
    return timedelta(seconds=x)


COLUMNS = ["trial", "start_time", "input", "my_command", "audio_s", "audio_kb", "gemini_latency_s",
           "heard_text", "gemini_reply", "generated_cmd", "step", "tool_call", "drone_command",
           "drone_response", "step_result", "step_time_s", "step_ok", "trial_total_s",
           "trial_status", "notes"]


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0] + ".csv"
    with open(src, encoding="utf-8") as f:
        rows = to_rows(parse(f))
    # utf-8-sig so Excel on Windows opens it with the right encoding.
    with open(dst, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {dst}")


if __name__ == "__main__":
    main()
