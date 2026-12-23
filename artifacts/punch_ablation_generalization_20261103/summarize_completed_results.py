"""Recount completed evaluations from episode rows; preserve all raw result JSONs."""
from collections import defaultdict
from pathlib import Path
from datetime import datetime, timezone, timedelta
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
progress = json.loads((HERE / 'progress.json').read_text(encoding='utf-8'))
plan = json.loads((HERE / 'study_plan.json').read_text(encoding='utf-8'))
assert progress['status'] == 'SUCCEEDED' and progress['shell_exit_code'] == 0
assert len(progress['completed']) == len(plan['jobs']) == 17
groups = defaultdict(lambda: {'episodes': 0, 'on_time_hit': 0,
    'hit_without_on_time': 0, 'never_hit': 0, 'early_termination': 0,
    'ood_episodes': 0, 'ood_hits': 0, 'mean_min_distance_values_m': [], 'seeds': []})
details = []
for row in progress['completed']:
    if row['kind'] != 'eval':
        continue
    data = json.loads((HERE / row['name'] / 'result.json').read_text(encoding='utf-8'))
    episodes = data['episode_results']
    assert data['requested_episodes'] == data['completed_episodes'] == len(episodes) == 320
    assert not data['stopped_by_step_limit']
    assert data['seed'] == row['seed'] and data['num_envs'] == 32
    assert data['algorithm_class'] == 'AMPPPOWeighted'
    assert data['episode_length_s'] == 3 and data['control_dt_s'] == 0.02
    assert data['target_range_scale'] == row['scale']
    assert data['terminal_measurements'] == 'captured before automatic reset'
    counts = [0, 0, 0]
    for episode in episodes:
        assert math.isfinite(episode['min_distance_m'])
        assert not episode['on_time_hit'] or episode['geom_hit']
        assert episode['commands_in_episode'] == 1
        category = 0 if episode['on_time_hit'] else 1 if episode['geom_hit'] else 2
        counts[category] += 1
        point = episode['initial_target_b']
        inside = all(lo - 1e-7 <= value <= hi + 1e-7 for value, (lo, hi)
                     in zip(point, plan['training_ranges'].values()))
        assert inside == episode['in_training_target_box']
    assert counts[0] == data['hit_successes'] == row['hits']
    assert counts[0] + counts[1] == data['geom_hit_episodes']
    early = sum(not episode['timeout'] for episode in episodes)
    assert early == data['fall_or_early_termination'] == row['early_terminations']
    ood = [episode for episode in episodes if not episode['in_training_target_box']]
    ood_hits = sum(episode['on_time_hit'] for episode in ood)
    assert len(ood) == row['outside_training_box_episodes']
    assert ood_hits == row['outside_training_box_hits']
    key = row['model'] + '_scale' + str(row['scale'])
    group = groups[key]
    for key_name, value in zip(['on_time_hit', 'hit_without_on_time', 'never_hit'], counts):
        group[key_name] += value
    group['episodes'] += len(episodes)
    group['early_termination'] += early
    group['ood_episodes'] += len(ood)
    group['ood_hits'] += ood_hits
    group['mean_min_distance_values_m'].extend(episode['min_distance_m'] for episode in episodes)
    group['seeds'].append({'seed': row['seed'], 'hits': counts[0], 'episodes': 320})
    details.append({'name': row['name'], 'checkpoint': data['checkpoint'],
                    'three_way_counts': counts, 'early_termination': early})

for key, group in groups.items():
    assert group['episodes'] == 960
    assert sorted(seed['seed'] for seed in group['seeds']) == [42, 43, 44]
    group['success_rate'] = group['on_time_hit'] / group['episodes']
    group['ood_success_rate'] = group['ood_hits'] / group['ood_episodes'] if group['ood_episodes'] else None
    values = group.pop('mean_min_distance_values_m')
    group['mean_min_distance_m'] = sum(values) / len(values)

c = next(row for row in progress['completed'] if row['name'] == 'C_formal')
checkpoint = HERE / 'C_formal/model_5000.pt'
digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
assert digest == c['sha256']
summary = {
    'checked_at_beijing': datetime.now(timezone(timedelta(hours=8))).isoformat(),
    'queue_finished_at_beijing': datetime.fromisoformat(progress['updated_at']).astimezone(
        timezone(timedelta(hours=8))).isoformat(),
    'queue_status': progress['status'], 'completed_stages': len(progress['completed']),
    'evaluations': len(details), 'total_evaluation_episodes': sum(g['episodes'] for g in groups.values()),
    'C_checkpoint_sha256_verified': digest, 'groups': dict(groups), 'details': details}
(HERE / 'completed_results_audit.json').write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family': font.get_name(), 'axes.unicode_minus': False,
                     'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6))
specs = [(['A_scale1', 'C_scale1', 'B_scale1'],
          ['A：旧手速项\n无成功奖励', 'C：旧手速项\n＋成功奖励', 'B：关闭旧项\n＋成功奖励'],
          ['#8a96a3', '#30a898', '#377ed0'], '原目标范围：每轴4厘米'),
         (['B_scale1', 'B_scale3', 'B_scale5'], ['4厘米', '12厘米', '20厘米'],
          ['#377ed0', '#6499d8', '#a8b9d0'], '同一个B模型：扩大目标范围')]
for ax, (keys, labels, colors, title) in zip(axes, specs):
    rates = [groups[k]['success_rate'] * 100 for k in keys]
    ax.bar(range(3), rates, color=colors, width=0.58)
    for i, (key, rate) in enumerate(zip(keys, rates)):
        group = groups[key]
        ax.scatter([i - 0.12, i, i + 0.12],
                   [s['hits'] / s['episodes'] * 100 for s in group['seeds']],
                   s=25, facecolors='white', edgecolors='#222222', linewidth=0.8, zorder=3)
        percent = (Decimal(group['on_time_hit']) * 100 / Decimal(group['episodes'])).quantize(
            Decimal('0.01'), rounding=ROUND_HALF_UP)
        ax.text(i, rate + 4.5, f"{percent}%\n{group['on_time_hit']}/{group['episodes']}",
                ha='center', va='bottom', fontsize=10)
    ax.set_xticks(range(3), labels)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel('按时命中率（%）')
    ax.set_title(title, pad=17)
    ax.grid(axis='y', alpha=0.15)
    ax.set_axisbelow(True)
fig.suptitle('AMP补充实验：奖励对照与目标泛化', fontsize=15, y=0.99)
fig.text(0.5, 0.015,
         '每柱合计3个评估种子×320回合；白点为各评估种子结果。每种奖励配置仅有1次训练，不表示训练方差。',
         ha='center', fontsize=9, color='#444444')
fig.tight_layout(rect=[0, 0.055, 1, 0.95])
fig.savefig(HERE / '奖励对照与目标泛化_最终结果.png', dpi=180)
plt.close(fig)
print(json.dumps({'groups': dict(groups), 'verified_evaluation_episodes': summary['total_evaluation_episodes'],
                  'C_model_hash_verified': True}, ensure_ascii=True, indent=2))
