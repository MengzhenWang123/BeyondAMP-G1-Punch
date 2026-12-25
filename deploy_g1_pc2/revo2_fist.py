"""BrainCo Revo 2 tactile hand three-stage anti-collision fist / rest controller for G1 PC2 (g1-sdk311).

Auto-detects Left (slave_id=0x7E / 126) and Right (slave_id=0x7F / 127) across /dev/ttyCH343USB0..1
so swapped USB port numbering never sends commands to the wrong hand.

Usage on PC2:
  /home/unitree/miniconda3/envs/g1-sdk311/bin/python revo2_fist.py fist
  /home/unitree/miniconda3/envs/g1-sdk311/bin/python revo2_fist.py rest
  /home/unitree/miniconda3/envs/g1-sdk311/bin/python revo2_fist.py open
"""
import asyncio
import sys
import time

sys.path.insert(0, "/home/unitree/g1-bringup/brainco-hand-sdk/python")
from common_imports import libstark, modbus_open

REST       = [400, 400,  50,  50,  50,  50]
OPEN       = [  0,   0,   0,   0,   0,   0]
FIST_4F    = [  0,   0, 900, 900, 900, 900]  # Stage 1: curl all 4 fingers first (thumb completely clear)
FIST_TAUX  = [  0, 860, 900, 900, 900, 900]  # Stage 2: oppose thumb_aux cleanly
FIST_FULL  = [480, 860, 900, 900, 900, 900]  # Stage 3: lock thumb_flex over 4 curled fingers
SPEED      = [450, 450, 450, 450, 450, 450]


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


async def move_and_wait(hands, target, speed=SPEED, check_idx=(0, 1, 2, 3, 4, 5), tol=60, timeout_s=2.2):
    t0 = time.monotonic()
    last_send = 0.0
    while True:
        now = time.monotonic()
        if now - last_send >= 0.35:
            await asyncio.gather(*[
                c.set_finger_positions_and_speeds(sid, target, speed)
                for c, sid, _ in hands.values()
            ])
            last_send = now
        await asyncio.sleep(0.15)
        all_ok = True
        for side, (c, sid, _) in hands.items():
            st = await c.get_motor_status(sid)
            pos = list(getattr(st, "positions", []))
            if len(pos) == 6:
                if any(abs(pos[i] - target[i]) > tol for i in check_idx):
                    all_ok = False
        if all_ok or (time.monotonic() - t0) >= timeout_s:
            break


async def print_status(hands, label=""):
    for side, (c, sid, _) in hands.items():
        st = await c.get_motor_status(sid)
        pos = list(getattr(st, "positions", []))
        print(f"[Revo2] {label} {side:5s} pos={pos}", flush=True)


async def set_pose(mode: str):
    hands = await open_both_hands()
    if not hands:
        raise RuntimeError("No Revo2 hands detected on /dev/ttyCH343USB0..1")
    try:
        if mode == "fist":
            # Clear thumb first so it never blocks fingers
            await move_and_wait(hands, OPEN, check_idx=(0, 1), tol=80, timeout_s=1.0)
            # Stage 1: curl all 4 fingers completely
            await move_and_wait(hands, FIST_4F, check_idx=(2, 3, 4, 5), tol=60, timeout_s=2.2)
            # Stage 2: oppose thumb_aux
            await move_and_wait(hands, FIST_TAUX, check_idx=(1,), tol=80, timeout_s=1.0)
            # Stage 3: close thumb_flex over 4 fingers
            await move_and_wait(hands, FIST_FULL, check_idx=(0, 1, 2, 3, 4, 5), tol=70, timeout_s=1.5)
            await print_status(hands, "FIST")
            print("[Revo2] Three-stage FIST locked OK.", flush=True)
        elif mode == "rest":
            await move_and_wait(hands, REST, timeout_s=1.5)
            await print_status(hands, "REST")
            print("[Revo2] Returned to natural REST pose.", flush=True)
        elif mode == "open":
            await move_and_wait(hands, OPEN, timeout_s=1.5)
            await print_status(hands, "OPEN")
            print("[Revo2] Opened hands.", flush=True)
        else:
            raise ValueError(f"Unknown mode: {mode} (use fist | rest | open)")
    finally:
        for c, _, _ in hands.values():
            libstark.modbus_close(c)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fist"
    asyncio.run(set_pose(cmd))
