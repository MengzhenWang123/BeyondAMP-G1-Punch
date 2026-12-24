"""BrainCo Revo 2 tactile hand two-stage fist / rest controller for G1 PC2 (g1-sdk311).

Auto-detects Left (slave_id=0x7E / 126) and Right (slave_id=0x7F / 127) across /dev/ttyCH343USB0..1
so swapped USB port numbering never sends commands to the wrong hand.

Usage on PC2:
  /home/unitree/miniconda3/envs/g1-sdk311/bin/python revo2_fist.py fist
  /home/unitree/miniconda3/envs/g1-sdk311/bin/python revo2_fist.py rest
  /home/unitree/miniconda3/envs/g1-sdk311/bin/python revo2_fist.py open
"""
import asyncio
import sys

sys.path.insert(0, "/home/unitree/g1-bringup/brainco-hand-sdk/python")
from common_imports import libstark, modbus_open

REST      = [400, 400,  50,  50,  50,  50]
OPEN      = [200, 200,   0,   0,   0,   0]
FIST4     = [200, 200, 850, 850, 850, 850]  # Stage 1: curl 4 fingers first (avoid thumb collision)
FIST_FULL = [550, 620, 850, 850, 850, 850]  # Stage 2: close thumb cleanly over 4 fingers
SPEED     = [300, 300, 300, 300, 300, 300]


async def open_both_hands():
    hands = {}
    for port in ("/dev/ttyCH343USB0", "/dev/ttyCH343USB1"):
        try:
            _, det_port, baud, sid = await libstark.auto_detect_modbus_revo2(port, True)
            client = await modbus_open(det_port, baud)
            await client.get_device_info(sid)
            side = "left" if sid == 0x7E else "right"
            hands[side] = (client, sid, det_port)
            print(f"[Revo2] Detected {side:5s} hand on {det_port} (id=0x{sid:02x})", flush=True)
        except Exception as e:
            print(f"[Revo2] Warning: failed probing {port}: {e}", flush=True)
    return hands


async def set_pose(mode: str):
    hands = await open_both_hands()
    if not hands:
        raise RuntimeError("No Revo2 hands detected on /dev/ttyCH343USB0..1")
    try:
        if mode == "fist":
            await asyncio.gather(*[c.set_finger_positions_and_speeds(sid, FIST4, SPEED) for c, sid, _ in hands.values()])
            await asyncio.sleep(1.1)
            await asyncio.gather(*[c.set_finger_positions_and_speeds(sid, FIST_FULL, SPEED) for c, sid, _ in hands.values()])
            await asyncio.sleep(1.1)
            print("[Revo2] Two-stage FIST locked OK.", flush=True)
        elif mode == "rest":
            await asyncio.gather(*[c.set_finger_positions_and_speeds(sid, REST, SPEED) for c, sid, _ in hands.values()])
            await asyncio.sleep(1.0)
            print("[Revo2] Returned to natural REST pose.", flush=True)
        elif mode == "open":
            await asyncio.gather(*[c.set_finger_positions_and_speeds(sid, OPEN, SPEED) for c, sid, _ in hands.values()])
            await asyncio.sleep(1.0)
            print("[Revo2] Opened hands.", flush=True)
        else:
            raise ValueError(f"Unknown mode: {mode} (use fist | rest | open)")
    finally:
        for c, _, _ in hands.values():
            libstark.modbus_close(c)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fist"
    asyncio.run(set_pose(cmd))
