"""Render 18s 4-ball continuous no-reset MuJoCo replay video (WAIT -> A -> B -> C -> D -> WAIT)."""

import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache(None)
def get_font(size: int):
    for p in (
        "/mnt/c/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "/mnt/c/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simhei.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render_video(npz_path: Path, out_mp4: Path, title: str, env_idx: int = 0):
    root = Path("/mnt/c/Users/86133/Documents/ChatGPT/beyound/artifacts")
    if not root.is_dir():
        root = Path(r"C:\Users\86133\Documents\ChatGPT\beyound\artifacts")
    robot_dir = root / "php_final_review_20261120" / "replay_assets" / "g1"
    xml = (
        (robot_dir / "g1_29dof.xml")
        .read_text(encoding="utf-8")
        .replace("./meshes/", (robot_dir / "meshes").as_posix() + "/")
        .replace(
            "<worldbody>",
            '<visual><global offwidth="960" offheight="720"/><quality shadowsize="1024" offsamples="2"/>'
            '<headlight ambient=".54 .54 .58" diffuse=".52 .52 .56" specular=".16 .16 .16"/></visual>'
            '<asset><texture name="grid" type="2d" builtin="checker" rgb1=".22 .28 .37" rgb2=".26 .33 .42" width="128" height="128"/>'
            '<material name="ground" texture="grid" texrepeat="2 2" texuniform="true"/></asset>'
            '<worldbody><light pos="1 -2 4" dir="-.2 .4 -1"/><geom type="plane" name="floor" size="0 0 .1" material="ground"/>',
        )
    )
    m = mj.MjModel.from_xml_string(xml)
    print("[R] model loaded", flush=True)
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.16, -0.06, 0.78]
    cam.distance = 2.05
    cam.elevation = -10
    cam.azimuth = 128
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0

    ff = next((root / "amp_g1_target_review" / "lib" / "imageio_ffmpeg" / "binaries").glob("ffmpeg*.exe"))

    z = np.load(npz_path, allow_pickle=True)
    root_pos = z["root_pos"][:, env_idx].astype(float)
    root_quat = z["root_quat"][:, env_idx].astype(float)
    jpos = z["joint_pos"][:, env_idx].astype(float)
    hand_w = z["hand_w"][:, env_idx].astype(float)
    target_w = z["target_w"][:, env_idx].astype(float)
    phase = z["phase"][:, env_idx].astype(int)
    ball_vis = z["ball_vis"][:, env_idx].astype(bool)
    hit = z["hit"][:, env_idx].astype(bool)
    ball_id = z["ball_id"][:, env_idx].astype(int)
    dist = z["dist"][:, env_idx].astype(float)
    hand_spd = z["hand_spd"][:, env_idx].astype(float)
    balls = z["balls"][:, env_idx].astype(float)  # [4, 3]
    names = [str(x) for x in z["joint_names"]]
    idx = [names.index(m.joint(i + 1).name) for i in range(29)]

    # Align initial xy & yaw to canonical view
    origin = root_pos[0].copy()
    origin[2] = 0.0
    yaw = 2.0 * np.arctan2(root_quat[0, 3], root_quat[0, 0])
    co, si = np.cos(yaw), np.sin(yaw)
    rot = np.array([[co, si, 0.0], [-si, co, 0.0], [0.0, 0.0, 1.0]])
    root_pos_c = (root_pos - origin) @ rot.T
    hand_c = (hand_w - origin) @ rot.T
    target_c = (target_w - origin) @ rot.T
    q_align = np.array([np.cos(yaw / 2.0), 0.0, 0.0, -np.sin(yaw / 2.0)])

    # Precompute cumulative hit status for A/B/C/D
    ball_hit_ever = [False, False, False, False]
    ball_names = ["球 A", "球 B", "球 C", "球 D"]
    T = len(root_pos)

    W, H = 1280, 720
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_for_ff = str(out_mp4)
    if out_for_ff.startswith("/mnt/c/"):
        out_for_ff = "C:/" + out_for_ff[len("/mnt/c/"):]
    proc = subprocess.Popen(
        [
            str(ff), "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "25", "-i", "-",
            "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_for_ff,
        ],
        stdin=subprocess.PIPE,
    )

    print("[R] starting Renderer...", flush=True)
    with mj.Renderer(m, 620, 860) as rnd:
        print("[R] Renderer ready!", flush=True)
        for i in range(0, T, 2):
            bid = int(ball_id[i])
            if bid >= 0 and hit[i]:
                ball_hit_ever[bid] = True

            d.qpos[:3] = root_pos_c[i]
            mj.mju_mulQuat(d.qpos[3:7], q_align, root_quat[i])
            d.qpos[7:] = jpos[i][idx]
            mj.mj_forward(m, d)
            rnd.update_scene(d, camera=cam, scene_option=opt)
            sc = rnd.scene

            def add_sphere(pos, radius, rgba):
                g = sc.geoms[sc.ngeom]
                mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, radius), pos, np.eye(3).ravel(), np.array(rgba, dtype=np.float32))
                sc.ngeom += 1

            # Draw target sphere only when visible (red=active unhit, green=hit & latched in place)
            if ball_vis[i]:
                is_green = bool(hit[i]) or (bid >= 0 and ball_hit_ever[bid])
                add_sphere(target_c[i], 0.030, [0.06, 0.95, 0.42, 1.0] if is_green else [1.0, 0.16, 0.06, 1.0])

            # Draw right fist tip + short trail
            add_sphere(hand_c[i], 0.017, [0.05, 0.78, 1.0, 1.0])
            for j in range(max(0, i - 10), i):
                add_sphere(hand_c[j], 0.006, [0.05, 0.80, 1.0, 0.65])

            im = Image.new("RGB", (W, H), "#0c1727")
            im.paste(Image.fromarray(rnd.render()), (16, 62))
            pen = ImageDraw.Draw(im)

            def txt(x, y, s, size=20, c="#e8effa", align="lm"):
                pen.text((x, y), s, fill=c, font=get_font(size), anchor=align)

            # Header
            txt(20, 31, title, 24, "#eef5ff")
            txt(W - 20, 31, f"连续无 Reset   |   {i * 0.02:5.2f} s / 18.00 s", 22, "#57e2ca", "rm")

            # Right panel
            px = 892
            pen.rectangle((px, 62, W - 16, 682), fill="#152438", outline="#28405e", width=2)

            ph = int(phase[i])
            if ph == 0:
                if ball_vis[i]:
                    ph_txt, ph_col = "等待 WAIT（原球锁存不复拳）", "#6ee7b7"
                else:
                    ph_txt, ph_col = "无球等待 WAIT（站稳静立）", "#93c5fd"
            elif ph == 1:
                ph_txt, ph_col = f"出拳击打 ATTACK · {ball_names[bid]}", "#fca5a5"
            else:
                ph_txt, ph_col = f"收拳恢复 RECOVER · {ball_names[bid]}", "#fcd34d"

            txt(px + 18, 96, "当前状态", 17, "#9bb3cc")
            txt(px + 18, 130, ph_txt, 22, ph_col)

            # 4-ball scoreboard
            txt(px + 18, 182, "四连球连续任务进度（3 cm 判定）", 17, "#9bb3cc")
            for k in range(4):
                yy = 218 + k * 54
                bx, by, bz = balls[k] * 100.0
                active_k = (bid == k and ph == 1)
                done_k = ball_hit_ever[k]
                box_col = "#16382c" if done_k else ("#3f1d24" if active_k else "#1c2e46")
                pen.rectangle((px + 16, yy - 18, W - 32, yy + 24), fill=box_col, outline="#2e4a6b")
                status_s = "已命中" if done_k else ("击打中" if active_k else "待触发")
                st_col = "#4ade80" if done_k else ("#fb7185" if active_k else "#94a3b8")
                txt(px + 28, yy + 3, f"{ball_names[k]}  ({bx:.0f}, {by:.0f}, {bz:.0f}) cm", 17, "#e2e8f0")
                txt(W - 44, yy + 3, status_s, 18, st_col, "rm")

            # Live kinematics
            txt(px + 18, 456, "实时运动学指标", 17, "#9bb3cc")
            d_str = f"{dist[i] * 100:.1f} cm" if ball_vis[i] else "--（无球）"
            txt(px + 18, 492, f"拳端-目标距离：{d_str}", 20, "#f1f5f9")
            txt(px + 18, 534, f"右拳线速度：{hand_spd[i]:.2f} m/s", 20, "#f1f5f9")
            txt(px + 18, 576, f"累计命中：{sum(ball_hit_ever)} / 4", 22, "#4ade80")

            # Legend
            txt(px + 18, 628, "红球：待击打   绿球：已命中锁存", 16, "#cbd5e1")
            txt(px + 18, 656, "蓝点：右拳前端   全程无机器人 Reset", 16, "#cbd5e1")

            # Footer
            txt(20, 700, "Isaac Lab 18s 连续轨迹 MuJoCo 几何回放（无 IK / 无实体碰撞）", 16, "#94a3b8")

            proc.stdin.write(im.tobytes())

    proc.stdin.close()
    rc = proc.wait()
    assert rc == 0, f"ffmpeg failed with rc={rc}"
    print(f"RENDERED_VIDEO_OK {out_mp4}", flush=True)


if __name__ == "__main__":
    npz = Path(sys.argv[1])
    out = Path(sys.argv[2])
    title = sys.argv[3]
    env_idx = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    render_video(npz, out, title, env_idx)
