# Isaac Sim 5.1 出拳评估地面资源

这些文件来自 NVIDIA 原始发布地址，保持下载内容不变。`manifest.json` 记录来源 URL、文件大小和 SHA256。包含原版 `default_environment.usd` 及其三个相对路径贴图；`OmniPBR.mdl` 由已安装的 Isaac Sim 提供。

`evaluate_punch.py` 将当前评估进程的 Isaac 资产根目录指向本目录，避免每次创建地面都依赖服务器外网访问。只缓存本次任务需要的地面，不是完整 Isaac 资产包。其他使用在线资产的任务需要另行准备对应资源。

地面碰撞、缩放和摩擦等仍由原 USD 与原任务配置决定。没有用新建平面替换原模型，也没有修改出拳目标或奖励。
