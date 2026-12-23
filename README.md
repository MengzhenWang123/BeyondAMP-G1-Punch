# BeyondAMP · G1 视觉引导出拳（实验归档）

基于 Renforce-Dynamics/beyondAMP 的 Unitree G1 强化学习出拳任务。通过 AMPPPOWeighted 结合 PPO 任务训练与 AMP 运动风格奖励，研究随机目标击打精度、出拳后收拳及身体恢复，并准备视觉引导和 Sim2Real。

这是个人实验的**私有归档**，保留上游工程结构及各训练版本。上游代码、机器人模型与第三方资源的作者和授权仍归其原权利人所有。上游项目：https://github.com/Renforce-Dynamics/beyondAMP 。AMP 论文：https://arxiv.org/abs/2104.02180 。本归档不声明对整个上游项目的原创权利或另行授予第三方授权。

## 项目结果

- 2026-12-23 完成累计 12000 轮（5750 基础模型 + 6250 轮续训），单卡4096环境。
- 目标位置范围：骨盆坐标 X 30–50 cm、Y -24–0 cm、Z 10–32 cm。
- 200 Hz 物理步命中检测；策略 50 Hz。0.3–1.2 s 内拳端距目标小于3 cm、朝向速度超过0.5 m/s视为达标。
- 最终模型最近250轮训练命中率93.93%，最后50轮94.66%。12000独立评估仍待资源空闲。
- 11250轮独立随机目标评估（320回合）3/4/5 cm命中率94.38%/96.56%/97.81%；固定X=40 cm九宫格288回合均达到3 cm。该次实际奖励触发半径为5 cm，修正版评估将其统一到3 cm。
- 当前仍有重复挥拳与恢复不充分问题。下一阶段计划增加无球等待、一次任务触发、收拳恢复和连续新目标训练。当前为仿真几何评估和轨迹重放，尚未完成真机部署。

**[完整项目交接](BeyondAMP_G1视觉出拳_完整项目交接_20261223.md)**（仓库版已移除私密凭据，并保留历史运行信息）。

## 查看代码

| 目录/文件 | 内容 |
|---|---|
| [source/](source/) | 基础训练框架、AMP任务、机器人模型接口、第三方依赖源码 |
| [scripts/factoryIsaac/](scripts/factoryIsaac/) | train、play、评估和诊断脚本 |
| [recovery_v3/amp_tasks/](recovery_v3/amp_tasks/) | 200 Hz 检测、模拟视觉、时间编码和恢复奖励任务源码 |
| [precision_v4/rsl_rl_amp/](precision_v4/rsl_rl_amp/) | 最终训练实际使用的 runner、精度课程和 AMP/PPO |
| [precision_v4/start.sh](precision_v4/start.sh) | 正式12000轮训练的原启动入口（用于复现和审计） |
| [scripts/factoryIsaac/eval_windows_active3cm.py](scripts/factoryIsaac/eval_windows_active3cm.py) | 两时间窗、3/4/5 cm 的修正版评估源码 |
| [data/](data/) | G1 资产、出拳专家数据 |
| [assets/](assets/) | 本次 Isaac Lab 环境用到的本地地面资源，原有来源说明随文件保存 |
| [docs/learning/](docs/learning/) | 中文逐段代码、PPO、AMP、奖励和调用关系讲解 |
| [docs/annotated_source/](docs/annotated_source/) | 旧版中文注释源码，方便学习与对照 |
| [版本记录/BeyondAMP/](版本记录/BeyondAMP/) | 版本记录与差异 |

## 模型、结果与视频

| 阶段 | 权重与实测结果 |
|---|---|
| 5000轮 | [模型](artifacts/amp_ball_20261222/run/model_5000.pt)、[报告](artifacts/amp_ball_20261222/run/G1出拳训练与评估.html) |
| 5750轮 | [模型](artifacts/amp_ball_20261222/punch_recovery_v3/model_5750.pt)、基线轨迹同目录 |
| 11250轮 | [模型](artifacts/amp_ball_20261222/review_11250/model_11250.pt)、[608回合 CSV](artifacts/amp_ball_20261222/review_11250/episodes_11250.csv)、[九宫格视频](artifacts/amp_ball_20261222/review_11250/G1_11250_grid.mp4)、[随机案例视频](artifacts/amp_ball_20261222/review_11250/G1_11250_cases.mp4) |
| 12000轮 | [最终模型](artifacts/amp_ball_20261222/review_12000/model_12000.pt)、[训练曲线](artifacts/amp_ball_20261222/review_12000/training_hit.csv)、[参数](artifacts/amp_ball_20261222/review_12000/agent.yaml)、[完整训练日志（gzip）](artifacts/amp_ball_20261222/review_12000/precision_v4_20261222_222221.log.gz) |

轨迹原始 NPZ、视频、关键训练日志与配置均已归档。11月奖励消融与泛化的原始记录见 [历史实验](artifacts/punch_ablation_generalization_20261103/)，相机标定和坐标变换见 [Gemini335](artifacts/g1_gemini335_20261222/)。

最终模型 SHA256:
    
    4e7e6d4f9fe8139f7c6daa63d6b2334396aeb5b3a03cae5a1eef71347ac82762

## 运行环境和复现说明

正式实验在 Ubuntu 服务器的 wmz_sugar Conda 环境运行，Python 3.11.18，依赖 Isaac Sim/IsaacLab 及服务器已有运行时。GPU驱动、仿真器和 Conda 环境未打入Git；请参考上游安装要求、原启动环境及本仓库交接文档。训练脚本保留服务器历史路径、参数和版本约束，另一个服务器需要根据实际安装位置调整 PATH、PYTHONPATH 和 LD_LIBRARY_PATH；不要直接重复启动历史训练或修改已有检查点。读取以下源码和参数来配置新的训练版本。

在原205服务器项目根目录、已验证环境中，可通过以下入口评估实际12000模型：

~~~bash
bash precision_v4/windows_active3cm.sh "/path/to/model_12000.pt" final12000_eval
~~~

脚本会检查空闲 GPU 和诊断锁，第二个参数必须为未存在的输出目录名，退出码44表示没有合适的GPU。当前修正版已通过语法检查，实际独立评估仍要运行并核对结果。历史 launch 脚本使用特定项目目录，迁移时请按交接文档适配。原有视频重放脚本另依赖本地 MuJoCo G1 XML/mesh、字体和 ffmpeg 路径；归档中有已生成视频与轨迹。

## 仓库范围

包含服务器项目源码、任务版本、G1资产、专家数据、重要模型、原始轨迹、视频、训练与评估结果，以及主要中文讲解。运行时缓存、无关项目、完整所有训练检查点、个人求职资料、服务器登录密码、训练登记key和登录助手不纳入版本库。历史文档保留旧运行记录与路径，部分指向原电脑上未归档的辅助文件。

此仓库默认为私有，发布或改变可见性前，需要另外审核上游及资源授权、服务器和个人信息。
