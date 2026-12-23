# 2026-12-23 / 01：12000轮完成和独立评估口径修正

训练：5750→12000，6250追加轮，4096环境、24步、20次参数更新/轮，3厘米课程在8000轮完成，最终退出0。正式训练目录和结果见根目录交接文档。

评估问题：此前11250评估环境实际命中触发阈值为0.05 m，只额外统计0.03/0.04/0.05 m。新脚本在创建环境前设置0.03 m，原窗和新窗均用200 Hz记录三种距离判据。相应一致性断言改为对照3 cm真实命中。没有更改正式训练源码和检查点。

远端新增 scripts/factoryIsaac/eval_windows_active3cm.py 与 precision_v4/windows_active3cm.sh。启动包装仍使用诊断锁，25%以下利用率、超过20 GB空闲显存才尝试单卡评估。

验证：Python编译及 Bash 语法检查通过。首次启动 final12000_active3cm 返回44，无适合GPU，尚未运行实际评估。11:30原自动评估队列仍在等待。必须在负载允许时复测。

SHA256（与服务器核验）：
- eval_windows_active3cm.py: 010e088d4dccb5b19a7c9b1afc03f2f1505c1368e995933a056d066fe3cc5312
- windows_active3cm.sh: 4dc65901852f09dc42bb0b1e11c9ea0d1daf3ce27b9392ea703c323cc4f7904a

[差异](eval_active3cm.patch)；[修正版源码](eval_windows_active3cm.py)；[启动包装](windows_active3cm.sh)；[最新交接文档](../../../BeyondAMP_G1视觉出拳_完整项目交接_20261223.md)。
