import ollama
import json
import logging
import traceback
import os
import re
import sys
import time
import threading
from typing import Union

from config import (LLM_MODEL, LLM_THINK, LLM_KEEP_ALIVE, TELLO_COMMAND_TIMEOUT, SHOW_VIDEO_STREAM,
                    USE_REAL_DRONE, ALWAYS_USE_LLM, KEEPALIVE_INTERVAL, TELLO_IP)
from tello_tools import DroneTools
from video_streamer import VideoStreamer
from llm_tools import tools_definitions

# --- 根据配置选择导入 Tello 或 MockTello ---
if USE_REAL_DRONE:
    from djitellopy import Tello
else:
    from mock_tello import MockTello as Tello 

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# djitellopy prints every message through its own handler and then passes it on to the root
# logger configured above, so each line appeared twice. Keep only djitellopy's own output.
logging.getLogger('djitellopy').propagate = False
# The HTTP client used by ollama logs one line per request; that is noise here.
logging.getLogger('httpx').setLevel(logging.WARNING)

# 清空代理
for proxy in ['http_proxy', 'https_proxy', 'all_proxy', 'ALL_PROXY']:
    if proxy in os.environ:
        os.environ[proxy] = ''
        

# Every command sent to the drone must hold this lock, so that a keepalive query and a flight
# command are never sent at the same time and cannot read each other's reply.
drone_lock = threading.Lock()


def keepalive_loop(tello, stop_event: threading.Event):
    """
    While the drone is flying, query its battery every KEEPALIVE_INTERVAL seconds.

    A Tello lands by itself if it receives no command for 15 seconds while airborne. The main
    loop sends nothing while it waits for the user to type or for the LLM to respond, so this
    background thread periodically sends a query that does not move the drone, which resets
    that timer.
    """
    tello_logger = logging.getLogger('djitellopy')
    failures = 0
    while not stop_event.wait(KEEPALIVE_INTERVAL):
        if not tello.is_flying:
            failures = 0
            continue
        with drone_lock:
            if stop_event.is_set() or not tello.is_flying:
                continue
            # Temporarily raise djitellopy's log level so the console is not flooded with a
            # "Send command / Response" pair every few seconds.
            previous_level = tello_logger.level
            tello_logger.setLevel(logging.WARNING)
            try:
                tello.send_read_command("battery?")
                failures = 0
            except Exception as e:
                failures += 1
                # Warn only on the first failure and then every 5th one, to avoid flooding.
                if failures == 1 or failures % 5 == 0:
                    logging.warning(f"Keepalive query failed (attempt {failures}): {e}")
            finally:
                tello_logger.setLevel(previous_level)


# Only tools that are declared to the LLM may be called by it. Without this check a reply
# naming any other attribute of DroneTools (for example a private helper) would be executed.
ALLOWED_TOOLS = {tool['function']['name'] for tool in tools_definitions}

# Spellings of the rotation direction accepted by the direct-command parser.
ROTATE_DIRECTION_ALIASES = {
    'clockwise': 'clockwise',
    'cw': 'clockwise',
    'counter_clockwise': 'counter_clockwise',
    'counterclockwise': 'counter_clockwise',
    'counter-clockwise': 'counter_clockwise',
    'ccw': 'counter_clockwise',
}
UNIT_WORDS = {'cm', 'deg', 'degree', 'degrees', '°'}


def normalize_direct_command(parts: list) -> list:
    """
    Tidy up a typed "move" / "rotate" command so that small variations are still executed
    directly instead of being handed to the (much slower) LLM.

    Accepted variations: "rotate counter clockwise 90" (two words), "rotate cw 90" /
    "rotate ccw 90", a trailing unit word ("move left 30 cm"), and a unit glued to the
    number ("30cm", "90°").
    """
    parts = list(parts)
    if parts[0] == 'rotate':
        if len(parts) >= 3 and parts[1] == 'counter' and parts[2] == 'clockwise':
            parts[1:3] = ['counter_clockwise']
        if len(parts) >= 2:
            parts[1] = ROTATE_DIRECTION_ALIASES.get(parts[1], parts[1])
    if len(parts) == 4 and parts[3] in UNIT_WORDS:
        parts.pop()
    if len(parts) == 3:
        number_with_unit = re.fullmatch(r'(\d+)(cm|deg|degrees?|°)?', parts[2])
        if number_with_unit:
            parts[2] = number_with_unit.group(1)
    return parts


def extract_tool_calls(message) -> list:
    """
    Return the tool calls contained in an LLM reply as (name, arguments) pairs.

    Normally they arrive in the structured `tool_calls` field. With thinking turned off,
    qwen3 often writes the call as JSON text in the message content instead, e.g.
    {"name": "rotate", "arguments": {"direction": "clockwise", "degrees": 90}},
    so that form is parsed as a fallback.
    """
    calls = []
    for tool_call in (message.get('tool_calls') or []):
        function = tool_call['function']
        calls.append((function['name'], dict(function['arguments'] or {})))
    if calls:
        return calls

    content = message.get('content') or ''
    decoder = json.JSONDecoder()
    start = content.find('{')
    while start != -1:
        try:
            obj, end = decoder.raw_decode(content, start)
        except json.JSONDecodeError:
            start = content.find('{', start + 1)
            continue
        if (isinstance(obj, dict) and isinstance(obj.get('name'), str)
                and isinstance(obj.get('arguments', {}), dict)):
            calls.append((obj['name'], obj.get('arguments') or {}))
        start = content.find('{', end)
    return calls


def discard_typed_ahead_input():
    """
    Throw away anything typed while the previous command was still running.

    Commands such as takeoff block for several seconds. Keys pressed during that time stay
    in the terminal's buffer and were glued to the front of the next command: typing
    "move forwa" during takeoff and then "move forward 30" produced the single line
    "move forwamove forward 30", which could not be parsed and was handed to the LLM.
    """
    try:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        # Not a terminal (input is piped) or not a POSIX system: nothing to discard.
        pass


SYSTEM_PROMPT = '你是一个专业的无人机控制助手。根据用户的指令，调用合适的工具来精确控制无人机。你的回答应该简洁并确认执行的动作。'


def warm_up_llm():
    """
    Get the model ready before the first command needs it.

    The first request after a pause took about 7 seconds, while the drone hovered and
    waited: the model had to be loaded into memory and had to read the system prompt and
    the tool definitions for the first time. Sending one throw-away request with the same
    system prompt and tools pays both costs at startup instead. Its answer is discarded and
    no tool is executed. LLM_KEEP_ALIVE keeps the model loaded between commands.
    """
    try:
        started = time.time()
        ollama.chat(
            model=LLM_MODEL,
            messages=[{'role': 'system', 'content': SYSTEM_PROMPT},
                      {'role': 'user', 'content': '电量'}],
            tools=tools_definitions,
            think=LLM_THINK,
            keep_alive=LLM_KEEP_ALIVE
        )
        logging.info(f"LLM '{LLM_MODEL}' is loaded and ready ({time.time() - started:.1f}s).")
    except Exception as e:
        logging.warning(f"Could not preload the LLM (direct commands still work): {e}")


def try_direct_command_execution(prompt: str, drone_tools: DroneTools) -> Union[str, None]:
    prompt = prompt.strip().lower()
    parts = prompt.split()
    if not parts:
        return None
    command = parts[0]
    if command in ("move", "rotate"):
        parts = normalize_direct_command(parts)
    try:
        if command in ["takeoff", "land", "get_battery", "emergency_stop"]:
            if len(parts) == 1:
                tool_func = getattr(drone_tools, command)
                return tool_func()
            else:
                logging.warning(f"指令 '{command}' 不需要参数。")
                return None
        elif command == "move":
            if len(parts) == 3:
                direction = parts[1]
                distance = int(parts[2])
                return drone_tools.move(direction, distance)
            else:
                logging.warning("Move 指令格式错误，应为: move <direction> <distance>")
                return None
        elif command == "rotate":
            if len(parts) == 3:
                direction = parts[1]
                degrees = int(parts[2])
                return drone_tools.rotate(direction, degrees)
            else:
                logging.warning("Rotate 指令格式错误，应为: rotate <direction> <degrees>")
                return None
        else:
            return None
    except (ValueError, IndexError) as e:
        logging.warning(f"直接指令解析失败: {e}. 将交由LLM处理。")
        return None


def log_token_rate(response: dict, call_description: str):
    """从Ollama响应中计算并记录token生成速率。"""
    try:
        if 'eval_count' in response and 'eval_duration' in response and response['eval_duration'] > 0:
            eval_count = response['eval_count']
            duration_s = response['eval_duration'] / 1_000_000_000  
            tokens_per_second = eval_count / duration_s
            # ANSI escape codes for colors
            GREEN = '\033[92m'
            ENDC = '\033[0m'
            
            logging.info(f"{GREEN}LLM 性能 ({call_description}): "
                         f"{eval_count} tokens in {duration_s:.2f}s "
                         f"-> {tokens_per_second:.2f} tokens/s{ENDC}")
        else:
            logging.info(f"LLM 性能 ({call_description}): 无法获取速率统计。")
            
    except Exception as e:
        logging.warning(f"计算 token 速率时出错: {e}")


def main():
    # The real drone is reached at config.TELLO_IP (direct mode and router mode use different
    # addresses); the simulator needs no address.
    tello = Tello(host=TELLO_IP) if USE_REAL_DRONE else Tello()
    video_streamer = None
    keepalive_stop = threading.Event()
    if USE_REAL_DRONE:
        logging.info("--- 运行模式: 真实无人机 ---")
    else:
        logging.info("--- 运行模式: 模拟器调试 ---")
    if not ALWAYS_USE_LLM:
        logging.info("--- 指令模式: 混合模式 (优先直接执行) ---")
    else:
        logging.info("--- 指令模式: LLM模式 (所有指令经由大模型) ---")
        
    try:
        logging.info("正在连接到 Tello 无人机...")
        tello.connect()
        tello.set_speed(30)
        if USE_REAL_DRONE:
            tello.RESPONSE_TIMEOUT = TELLO_COMMAND_TIMEOUT
        logging.info("连接成功！")
        logging.info(f"无人机电量: {tello.get_battery()}%")
        tello.streamon()
        video_streamer = VideoStreamer(tello)
        video_streamer.start()
        if SHOW_VIDEO_STREAM:
            logging.info("视频流已启动。在弹出的窗口中按 'q' 键可随时退出程序。")
        else:
            logging.info("视频流处理已在后台启动（不显示画面）。")
        drone_tools = DroneTools(tello)
        threading.Thread(target=keepalive_loop, args=(tello, keepalive_stop), daemon=True).start()
        # Load the model in the background so the prompt is available immediately.
        threading.Thread(target=warm_up_llm, daemon=True).start()
        logging.info(f"Keepalive started: querying the drone every {KEEPALIVE_INTERVAL}s while flying, "
                     "to prevent the automatic landing after 15s without a command.")
        messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]

        # --- 主交互循环 ---
        while video_streamer.running:
            discard_typed_ahead_input()
            prompt = input(">>> 请输入指令 (输入 'quit' 退出): ")
            if prompt.lower() in ['quit', 'exit']:
                break
            
            direct_result = None
            if not ALWAYS_USE_LLM:
                with drone_lock:
                    direct_result = try_direct_command_execution(prompt, drone_tools)
            
            if direct_result:
                logging.info(f"直接指令执行结果: {direct_result}")
                continue
            
            logging.info("指令无法直接解析，转交LLM处理...")
            messages.append({'role': 'user', 'content': prompt})

            try:
                # 调用Ollama LLM
                response = ollama.chat(
                    model=LLM_MODEL,
                    messages=messages,
                    tools=tools_definitions,
                    think=LLM_THINK,
                    keep_alive=LLM_KEEP_ALIVE
                )
                log_token_rate(response, "工具决策")

                response_message = response['message']
                messages.append(response_message)

                tool_calls = extract_tool_calls(response_message)
                if not tool_calls:
                    logging.info(f"LLM: {response_message['content']}")
                    continue

                # 执行工具调用
                for func_name, args in tool_calls:
                    logging.info(f"LLM 正在尝试调用工具: `{func_name}` 参数: {args}")
                    if func_name in ALLOWED_TOOLS:
                        tool_func = getattr(drone_tools, func_name)
                        with drone_lock:
                            result = tool_func(**args)
                        logging.info(f"工具执行结果: {result}")
                        messages.append({'role': 'tool', 'content': result})
                    else:
                        logging.error(f"错误: LLM 尝试调用一个不存在的工具 '{func_name}'")
                        messages.append({
                            'role': 'tool',
                            'content': f"错误: 工具 '{func_name}' 不存在。"
                        })

                # 不再让LLM总结执行结果：动作已经完成，上面已直接打印工具执行结果，
                # 省去一次LLM调用（约5秒）。工具结果仍保留在 messages 中供后续对话参考。

            except Exception as e:
                logging.error(f"与LLM交互或执行工具时出错: {e}")
                logging.error(traceback.format_exc())

    except (KeyboardInterrupt, SystemExit):
        logging.info("程序被用户中断。")
    except Exception as e:
        logging.critical(f"发生致命错误: {e}")
        logging.critical(traceback.format_exc())
    finally:
        logging.info("开始执行清理程序...")
        keepalive_stop.set()
        if video_streamer and video_streamer.running:
            video_streamer.stop()

        if USE_REAL_DRONE and 'tello' in locals() and tello.is_flying:
            logging.warning("无人机仍在空中，正在执行自动降落...")
            # Hold the lock so the landing cannot collide with a keepalive query still in progress.
            with drone_lock:
                try:
                    tello.land()
                except Exception as e:
                    logging.error(f"自动降落失败，尝试紧急停止: {e}")
                    tello.emergency()
        
        if 'tello' in locals():
            try:
                tello.streamoff()
            except Exception as e:
                # Typically the drone has powered off or the Wi-Fi dropped, so the command
                # cannot be sent. Nothing is left to clean up on the drone in that case.
                logging.warning(f"Could not turn the video stream off (drone unreachable?): {e}")
                # Stop djitellopy from retrying the same command when the object is destroyed.
                tello.stream_on = False

        logging.info("程序已安全退出。")


if __name__ == "__main__":
    main()