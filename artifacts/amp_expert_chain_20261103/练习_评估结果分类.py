"""20分钟练习：只替换循环里的NotImplementedError，不修改评估结果。"""
import json
from pathlib import Path

workspace = Path(__file__).resolve().parents[2]
result_file = workspace / "artifacts/punch_ablation_generalization_20261103/B_scale5_seed42/result.json"
with result_file.open(encoding="utf-8") as file:
    data = json.load(file)

on_time_count = 0
hit_without_on_time_count = 0
never_hit_count = 0

for episode in data["episode_results"]:
    # 根据episode["on_time_hit"]、episode["geom_hit"]写if/elif/else。
    # 每个回合只给一个计数器加1。不要用timeout代替任务成功条件。
    # raise NotImplementedError("请用三类判断与计数替换这一行")
    if(episode["on_time_hit"]):
        on_time_count+=1
    elif(episode["geom_hit"]):
        hit_without_on_time_count+=1
    else:
        never_hit_count+=1

print("按时命中：", on_time_count)
print("曾满足距离/速度，但未按时命中：", hit_without_on_time_count)
print("从未满足距离/速度：", never_hit_count)
total = on_time_count + hit_without_on_time_count + never_hit_count
assert total == len(data["episode_results"]) == data["completed_episodes"]
print("分类总数：", total)
