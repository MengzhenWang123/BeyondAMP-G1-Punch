"""Inspect logged C-training scalars and plot them without starting simulation."""
import os
import sys
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# TensorBoard supports a lightweight TensorFlow stub for event-file reading.
# Blocking TensorFlow only in this process avoids loading its full runtime.
sys.modules['tensorflow'] = None
from pathlib import Path
import json
import math
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

HERE = Path(__file__).resolve().parent
event_file = next((HERE / 'C_formal').glob('events.out.tfevents.*'))
events = EventAccumulator(str(event_file), size_guidance={'scalars': 0})
events.Reload()
series = {}
stats = {}
for tag in events.Tags()['scalars']:
    rows = events.Scalars(tag)
    values = [r.value for r in rows]
    assert all(math.isfinite(value) for value in values), tag
    series[tag] = {'steps': [r.step for r in rows], 'values': values}
    stats[tag] = {'count': len(rows), 'first_step': rows[0].step,
                  'last_step': rows[-1].step, 'last': rows[-1].value,
                  'last_100_mean': float(np.mean(values[-100:])),
                  'min': min(values), 'max': max(values)}
for tag in ['Loss/value_function', 'Loss/surrogate', 'Loss/AMP', 'Loss/AMP_grad']:
    assert stats[tag]['count'] == 5000
    assert stats[tag]['first_step'] == 0 and stats[tag]['last_step'] == 4999
(HERE / 'C_formal/tensorboard_scalar_stats.json').write_text(
    json.dumps(stats, indent=2), encoding='utf-8')

font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family': font.get_name(), 'axes.unicode_minus': False,
                     'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
def draw(ax, tag, label, color):
    x = np.asarray(series[tag]['steps'])
    y = np.asarray(series[tag]['values'])
    ax.plot(x, y, color=color, alpha=0.12, linewidth=0.55)
    ax.plot(x[49:], np.convolve(y, np.ones(50) / 50, mode='valid'),
            color=color, linewidth=1.4, label=label)
    ax.set_xlabel('训练轮次（iteration）')
    ax.grid(alpha=0.15)

draw(axes[0, 0], 'Train/mean_reward', 'C组训练回合平均奖励', '#377ed0')
axes[0, 0].set_title('C组内部的奖励变化（不能直接跨奖励方案比较）')
axes[0, 0].set_ylabel('日志记录值')
draw(axes[0, 1], 'Train/mean_episode_length', '回合长度', '#30a898')
axes[0, 1].axhline(150, color='#555555', linestyle='--', linewidth=0.8, label='3秒＝150控制步')
axes[0, 1].set_title('训练中回合长度')
axes[0, 1].set_ylabel('控制步数')
axes[0, 1].legend(fontsize=8)
for tag, label, color in [('Loss/value_function', 'critic价值损失', '#377ed0'),
                           ('Loss/AMP', 'AMP判别器损失', '#e2923b'),
                           ('Loss/AMP_grad', '梯度惩罚项', '#30a898')]:
    draw(axes[1, 0], tag, label, color)
axes[1, 0].set_title('损失记录：全程已检查有限数值')
axes[1, 0].set_ylabel('损失值')
axes[1, 0].legend(fontsize=8)
draw(axes[1, 1], 'Episode/Episode_Reward/punch_success_reward', '首次成功项', '#377ed0')
draw(axes[1, 1], 'Episode/Episode_Reward/punch_on_time_hit_reward', '旧窗口内总手速项', '#e2923b')
axes[1, 1].set_title('两个奖励项的训练日志（不是正式成功率）')
axes[1, 1].set_ylabel('各项已按配置加权的日志值')
axes[1, 1].legend(fontsize=8)
fig.suptitle('C组：旧手速项0.3＋首次成功项50；2048环境×5000轮', fontsize=14)
fig.text(0.5, 0.015, '细线为原始日志，粗线为50轮移动平均；命中表现以独立评估的920/960为准。',
         ha='center', fontsize=9, color='#444444')
fig.tight_layout(rect=[0, 0.04, 1, 0.95])
fig.savefig(HERE / 'C组训练曲线_5000轮.png', dpi=170)
plt.close(fig)
print(json.dumps({'scalar_tags': len(stats), 'all_scalars_finite': True,
                  'final_training_step': stats['Loss/AMP']['last_step'],
                  'last100': {tag: stats[tag]['last_100_mean'] for tag in [
                    'Train/mean_reward', 'Train/mean_episode_length', 'Loss/value_function',
                    'Loss/AMP', 'Loss/AMP_grad', 'Policy/mean_noise_std']}}, indent=2))
