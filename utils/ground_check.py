"""
Tello 地面连线测试：只连线、读取状态，绝对不会起飞。

用法（电脑要先连上 TELLO-XXXXXX 的 Wi-Fi）：
    conda activate drone
    python utils/ground_check.py
"""
import logging
import sys

from djitellopy import Tello

logging.getLogger("djitellopy").setLevel(logging.WARNING)


def main():
    print("1/3 正在连线 Tello（约需 5 秒）...")
    tello = Tello()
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

    battery = tello.get_battery()
    print("\n3/3 结果：")
    if battery < 20:
        print(f"   ⚠️ 电量只有 {battery}%，Tello 低于约 10% 会拒绝起飞，建议先充电。")
    else:
        print("   ✅ 一切正常，可以准备第一次试飞。")

    tello.end()


if __name__ == "__main__":
    main()
