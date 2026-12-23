"""Read-only FK audit and local skeleton replay of the actual expert NPZ.

No simulator, policy, GPU, or training process is used. The replay is derived
from recorded body positions, not from a source human video.
"""
from pathlib import Path
import json
import math
import sys
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
data = np.load(OUT / "punch.npz")
names = json.loads((ROOT / "artifacts/joint_response_20261103/result_150353/metadata.json").read_text(encoding="utf-8"))["joint_order"]
model = ET.parse(ROOT / "artifacts/punch_ablation_generalization_20261103/g1_29dof.urdf").getroot()
joint_elements = model.findall("joint")
by_name = {j.attrib["name"]: j for j in joint_elements}
by_child = {j.find("child").attrib["link"]: j for j in joint_elements}
body_names = ["pelvis"] + [by_name[name].find("child").attrib["link"] for name in names]
body_index = {name: index for index, name in enumerate(body_names)}
fps = int(data["fps"].item())
count = len(data["joint_pos"])
positions = data["body_pos_w"].astype(float)


def quat_matrix(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def axis_rotation(axis, angle):
    a = axis / np.linalg.norm(axis)
    x, y, z = a
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) * math.cos(angle) + (1-math.cos(angle)) * np.outer(a, a) + math.sin(angle) * skew


def origin_matrix(joint):
    result = np.eye(4)
    origin = joint.find("origin")
    if origin is not None:
        xyz = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ")
        roll, pitch, yaw = np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ")
        result[:3, :3] = (axis_rotation(np.array([0., 0., 1.]), yaw)
                          @ axis_rotation(np.array([0., 1., 0.]), pitch)
                          @ axis_rotation(np.array([1., 0., 0.]), roll))
        result[:3, 3] = xyz
    return result


origins = {j.attrib["name"]: origin_matrix(j) for j in joint_elements}


def fk(frame):
    root = np.eye(4)
    root[:3, :3] = quat_matrix(data["body_quat_w"][frame, 0])
    root[:3, 3] = positions[frame, 0]
    transforms = {"pelvis": root}
    values = dict(zip(names, data["joint_pos"][frame]))

    def get(link):
        if link not in transforms:
            joint = by_child[link]
            transform = get(joint.find("parent").attrib["link"]) @ origins[joint.attrib["name"]]
            if joint.attrib["type"] == "revolute":
                rotation = np.eye(4)
                rotation[:3, :3] = axis_rotation(np.fromstring(joint.find("axis").attrib["xyz"], sep=" "), values[joint.attrib["name"]])
                transform = transform @ rotation
            transforms[link] = transform
        return transforms[link]

    for link in body_names + ["head_link"]:
        get(link)
    return transforms


audits = []
for frame in [0, 100, 400, count-1]:
    transforms = fk(frame)
    errors = np.linalg.norm(np.array([transforms[name][:3, 3] for name in body_names])-positions[frame], axis=1)
    audits.append({"frame": frame, "max_body_origin_error_m": float(errors.max())})
if max(item["max_body_origin_error_m"] for item in audits) > 0.0005:
    raise ValueError("Body order not established; do not draw inferred skeleton edges")

edges = []
for child, index in body_index.items():
    if index == 0:
        continue
    parent = by_child[child].find("parent").attrib["link"]
    while parent not in body_index:
        parent = by_child[parent].find("parent").attrib["link"]
    edges.append((body_index[parent], index))

initial_rotation = quat_matrix(data["body_quat_w"][0, 0])
origin = positions[0, 0].copy()
origin[2] = 0
view_positions = np.einsum("ij,fbj->fbi", initial_rotation.T, positions-origin)
head_com = np.fromstring(model.find("link[@name='head_link']/inertial/origin").attrib["xyz"], sep=" ")
# A link's frame origin need not lie inside its visible mesh. Mark the head's
# URDF center of mass, rather than drawing a head at the head_link origin.
heads = np.array([(fk(frame)["head_link"] @ np.r_[head_com,1])[:3] for frame in range(count)])
head_views = (initial_rotation.T @ (heads-origin).T).T

# Separate body-local reach measurements from the fixed-camera replay.
root_rotations = np.array([quat_matrix(q) for q in data["body_quat_w"][:, 0]])
local_positions = np.einsum("fji,fbj->fbi", root_rotations, positions-positions[:, :1])
hands = {side: body_index[f"{side}_wrist_yaw_link"] for side in ["left", "right"]}
motion_summary = {}
for side, index in hands.items():
    x = local_positions[:, index, 0]
    speed = np.linalg.norm(data["body_lin_vel_w"][:, index], axis=1)
    active = x > x.min() + .65 * (x.max()-x.min())
    boundaries = np.flatnonzero(np.diff(np.r_[False, active, False].astype(int)))
    intervals = []
    for start, stop in zip(boundaries[::2], boundaries[1::2]):
        if stop-start >= 3:
            peak = int(start + np.argmax(x[start:stop]))
            intervals.append({"start_s": round(start/fps,2), "end_s": round((stop-1)/fps,2), "peak_frame": peak, "peak_forward_reach_m": round(float(x[peak]),4)})
    motion_summary[side] = {"forward_reach_range_m": [float(x.min()), float(x.max())], "max_world_hand_speed_mps": float(speed.max()), "high_forward_reach_intervals_heuristic": intervals}

summary = {
    "frames": count, "fps": fps, "first_to_last_seconds": (count-1)/fps,
    "body_order_audit": audits, "body_names_under_verified_order": body_names,
    "root_position_min_world_m": positions[:,0].min(0).tolist(),
    "root_position_max_world_m": positions[:,0].max(0).tolist(),
    "hand_motion": motion_summary,
    "note": "Reach intervals are a numerical heuristic, not human action labels or task hit events. The animation directly replays expert body positions; the schematic head marker uses the URDF head center of mass. This is not the source human video or a trained policy rollout.",
}
(OUT / "motion_content_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

FONT = "C:/Windows/Fonts/msyh.ttc"
font = ImageFont.truetype(FONT, 16)
small = ImageFont.truetype(FONT, 13)
title_font = ImageFont.truetype(FONT, 22)
colors = {"left": "#2678bc", "right": "#d97b25", "body": "#607080"}
W, H = 900, 530
scale = 225


def draw_frame(frame):
    image = Image.new("RGB", (W,H), "#ffffff")
    draw = ImageDraw.Draw(image)
    draw.text((22,12), "专家参考动作 · punch.npz骨架回放", font=title_font, fill="#142333")
    draw.text((22,48), f"时间 {frame/fps:05.2f} 秒    数据帧 {frame}/772    蓝：左侧  橙：右侧", font=font, fill="#455565")
    for panel, axis in enumerate([1,0]):
        cx = 225 + panel*450
        baseline = 449
        label = "正面（左右按机器人自身定义）" if panel == 0 else "侧面（机器人前方 →）"
        draw.text((panel*450+32,86), label, font=font, fill="#243447")
        draw.line((panel*450+25,baseline,panel*450+425,baseline), fill="#d0d7de", width=2)
        for height in [.5,1,1.5]:
            y = baseline-height*scale
            draw.line((panel*450+25,y,panel*450+425,y), fill="#eff2f5", width=1)
        def project(point):
            return (int(cx+point[axis]*scale), int(baseline-point[2]*scale))
        points = view_positions[frame]
        for parent, child in edges:
            name = body_names[child]
            side = "left" if name.startswith("left") else "right" if name.startswith("right") else "body"
            draw.line((project(points[parent]),project(points[child])), fill=colors[side], width=6 if side!="body" else 9)
        for side, index in hands.items():
            trail = [project(view_positions[t,index]) for t in range(max(0,frame-12), frame+1,2)]
            if len(trail)>1:
                draw.line(trail, fill=colors[side], width=2)
            x,y = project(points[index])
            draw.ellipse((x-6,y-6,x+6,y+6), fill=colors[side])
        for index, point in enumerate(points):
            x,y=project(point)
            draw.ellipse((x-2,y-2,x+2,y+2),fill="#253545")
        head = project(head_views[frame])
        torso = project(points[body_index["torso_link"]])
        draw.line((torso,head), fill=colors["body"],width=7)
        draw.ellipse((head[0]-15,head[1]-23,head[0]+15,head[1]+10), fill="#e4e9ee", outline="#607080", width=2)
    draw.text((22,477), "直接显示专家数据中的运动；无目标球、无策略控制、无物理跟踪。",font=font,fill="#344454")
    draw.text((22,504), "这是数据回放，不是人体原视频，也不是训练结果录像。",font=small,fill="#526273")
    return image


# Show both regular time samples and the strongest right-hand reaches.
samples = list(np.linspace(0,count-1,8,dtype=int))
samples += [v["peak_frame"] for v in motion_summary["right"]["high_forward_reach_intervals_heuristic"]]
samples = sorted(set(samples))
columns = 3
thumb_size = (450,265)
sheet = Image.new("RGB",(columns*thumb_size[0],math.ceil(len(samples)/columns)*thumb_size[1]),"#ffffff")
for number, frame in enumerate(samples):
    sheet.paste(draw_frame(frame).resize(thumb_size,Image.Resampling.LANCZOS),((number%columns)*thumb_size[0],(number//columns)*thumb_size[1]))
sheet.save(OUT / "punch_reference_contact_sheet.png")

# Every second original frame gives a 25 fps, roughly 15.46 s data replay.
indices = list(range(0,count,2))
frames = [draw_frame(frame).convert("P",palette=Image.Palette.ADAPTIVE,colors=64) for frame in indices]
durations = [40]*(len(indices)-1)+[20]
frames[0].save(OUT/"punch_reference_replay.gif",save_all=True,append_images=frames[1:],duration=durations,loop=0,optimize=False)
if hasattr(sys.stdout,"reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
print(json.dumps({"body_order_audit":audits,"hand_motion":motion_summary,"replay_frames":len(frames),"replay_duration_ms":sum(durations),"outputs":["punch_reference_replay.gif","punch_reference_contact_sheet.png","motion_content_audit.json"]},ensure_ascii=False,indent=2))
