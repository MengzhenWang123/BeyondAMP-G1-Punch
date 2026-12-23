
## 2026-11-03 补充：C组奖励对照和目标泛化的登记队列

本次新增工程目录：`logs/punch_ablation_generalization_20261103_r1/`。原有训练入口、任务源码、模型和虚拟环境均未修改。

### 新增/改动文件

- `frozen/source/`与`frozen/scripts/factoryIsaac/`：冻结当前208个Python源文件；`assets`与`data`链接原资源。
- 冻结副本`train.py`：增加`--punch_old_speed_weight`覆盖及`--study_output_dir`有效配置记录；仅C组恢复旧项权重0.3，成功项50。
- 冻结副本`evaluate_punch.py`：增加`--target_range_scale=1/3/5`，逐回合保存初始目标及是否在训练目标盒内。成功条件、终止条件和策略推理不变。
- `run_study.sh`：17个前台顺序阶段；短测试、首批泛化、C正式训练、其余评估。由官方`trainreg run -- bash ...`持有整个队列。
- `validate_study.py`：检查有效配置、最终checkpoint ZIP、评估回合数和目标范围，缺失输出时停止队列；原始结果写入`progress.json`和`study_summary.json`。
- `study_plan.json`、`source_manifest.json`、`study_source_changes.json`、`reachability_grid.json`：冻结设计、代码哈希和静态位置检查，供复现。

### 验证与运行约束

服务器Bash语法、Python AST和源码改动隔离检查通过。两档目标盒各27个网格点完成URDF静态位置IK，包含实际受控的腰和右臂关节；不是动态平衡/碰撞保证。5倍范围首批评估另用实际USD核对这些姿态。

已通过官方隐藏输入认证账户`wangmengzhen`，登记任务`auth-baeccffc0017317582d42dfcb91f6203`；tmux会话`wmz_punch_study_20261103_r1`。没有保存个人key。

启动实测Kit多GPU关闭，计算/渲染卡为GPU6，CPU线程设置8；另有GPU0的6 MiB图形初始化。四个项目包均来自冻结目录。C短测试的解析配置与11月1日B模型配置比较，仅旧项权重、短测试环境数/轮次和run_name有差异；正式训练恢复原2048环境及5000轮。

完整队列的完成状态应读取`progress.json`和官方登记终态，不将登记成功视为全部训练/评估完成。

### 恢复和查看

`tmux attach -t wmz_punch_study_20261103_r1`进入本次会话；如需停止，Ctrl+C终止当前前台任务和后续队列。原工程默认行为无需恢复。保留输出作为证据；若重启任务，重新登记并使用新输出目录，不直接运行队列绕过登记。

查看：`cat logs/punch_ablation_generalization_20261103_r1/progress.json`；详细输出位于同目录`study.log`。本节仅记录脚本、配置、验证和恢复方法，不填写尚未取得的训练效果。
