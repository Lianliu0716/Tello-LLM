"""
Tello 地面连线测试：只连线、读取状态，绝对不会起飞。

用法（电脑要先连上 TELLO-XXXXXX 或 RMTT-XXXXXX 的 Wi-Fi）：
    conda activate drone
    python utils/ground_check.py
"""
import logging
import os
import sys

from djitellopy import Tello

# Make config.py in the parent directory importable no matter where this script is run from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TELLO_IP  # noqa: E402
from tello_tools import query_expansion  # noqa: E402

logging.getLogger("djitellopy").setLevel(logging.WARNING)


def main():
    print(f"1/3 正在连线 Tello（{TELLO_IP}，约需 5 秒）...")
    tello = Tello(host=TELLO_IP)
    tello.RESPONSE_TIMEOUT = 7
    try:
        tello.connect()
    except Exception as e:
        print(f"\n❌ 连线失败：{e}\n")
        msg = str(e).lower()
        if "state packet" in msg:
            print("   指令送出去了，但收不到无人机回传的状态资料。")
            print("   → 多半是 Windows 防火墙挡住了，请确认已执行开放 UDP 8889/8890/11111 的指令。")
        else:
            print("   可能原因：")
            print("   → 电脑的 Wi-Fi 没有连到 TELLO-XXXXXX")
            print("   → 无人机没开机，或指示灯不是黄灯闪烁")
            print("   → 无人机开机太久自动关闭了，请重新开机再试")
        sys.exit(1)

    print("   ✅ 连线成功！\n")
    print("2/3 读取无人机状态：")
    print(f"   电量     : {tello.get_battery()} %")
    print(f"   温度     : {tello.get_temperature()} °C")
    print(f"   高度     : {tello.get_height()} cm（在地上应为 0）")
    try:
        print(f"   SDK 版本 : {tello.query_sdk_version()}")
    except Exception:
        pass

    # 前方测距感测器（只有 RoboMaster TT 装上扩展模组才有）。
    # main.py 往前飞之前会靠它确认前方距离，读不到就会拒绝往前飞。
    front_ok = False
    try:
        # query_expansion skips the "unknown command: keepalive" noise packet this drone
        # sends before every real expansion reply.
        response = str(query_expansion(tello, "EXT tof?", "tof") or "no tof reply").strip()
        parts = response.split()
        if len(parts) == 2 and parts[0] == "tof" and parts[1].isdigit():
            front_ok = True
            mm = int(parts[1])
            note = "前方没有障碍物（超出量程）" if mm >= 8000 else "用手挡在前面，数字应该会变小"
            print(f"   前方测距 : {mm // 10} cm（{note}）")
        else:
            print(f"   前方测距 : 读不到（无人机回传: {response!r}）")
    except Exception as e:
        print(f"   前方测距 : 读不到（{e}）")

    battery = tello.get_battery()
    print("\n3/3 结果：")
    if battery < 20:
        print(f"   ⚠️ 电量只有 {battery}%，Tello 低于约 10% 会拒绝起飞，建议先充电。")
    else:
        print("   ✅ 一切正常，可以准备第一次试飞。")
    if not front_ok:
        print("   ⚠️ 读不到前方测距感测器，main.py 会拒绝所有“往前飞”的指令。")
        print("      → 确认扩展模组已装好并接上，或把 config.py 的 REQUIRE_FRONT_SENSOR 改为 False。")

    tello.end()


if __name__ == "__main__":
    main()
