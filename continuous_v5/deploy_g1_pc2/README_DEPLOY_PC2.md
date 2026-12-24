# G1 EDU PC2 实机部署指南（`v5.8-stable` + Orbbec Gemini 335 + 强脑 Revo2）

## 1. 部署架构（推荐：全栈跑在 G1 机载 PC2 Orin NX）
- **运行位置**：G1 机载 PC2（`unitree@192.168.123.164`），使用机载已配好的全合一环境 `/home/unitree/miniconda3/envs/g1-sdk311/bin/python`；
- **外部电脑角色**：网线直连 G1 顶部 4/5 号口（静态 IP `192.168.123.222/24`，**网关与 DNS 留空**），仅用于 `ssh unitree@192.168.123.164` 启动脚本和按键操作（**严禁在 Windows WSL 下直发 50 Hz CycloneDDS `rt/lowcmd`**）；
- **推理速度**：`policy_3700.npz` / `policy_4100.npz` 为 1.2 MB 纯 NumPy 4 层 MLP，在 Orin NX CPU 上单步推理 `< 0.3 ms`（50 Hz 周期 20 ms 余量充足）。

## 2. 上传到 PC2（在开发电脑终端执行）
```bash
scp -r deploy_g1_pc2 unitree@192.168.123.164:~/g1-bringup/
scp policy_3700.npz policy_4100.npz unitree@192.168.123.164:~/g1-bringup/deploy_g1_pc2/
```

## 3. 安全上机 6 步 SOP（严格遵守龙门架悬挂红线）
1. **悬挂通电**：挂上龙门架（双脚离地 5~15 cm，万向轮锁死，前方净空 0.5 m），开机等机身**紫灯（零力矩）**且 Revo2 手背**绿灯常亮**。
2. **切入调试模式（三步验姿）**：实体遥控器依次按 **`L2 + B`**（阻尼橙灯）→ **`L2 + R2`**（释放主运控进黄灯调试）→ **`L2 + A`**（验姿）→ **`L2 + B`**（回软阻尼）。*不要切原厂行走步态，不要启动 `brainco_ws / arm_sdk`。*
3. **只读自检（不发控制指令）**：
   ```bash
   /home/unitree/miniconda3/envs/g1-sdk311/bin/python ~/g1-bringup/deploy_g1_pc2/deploy_punch_pc2.py \
     --iface eth0 --policy ~/g1-bringup/deploy_g1_pc2/policy_3700.npz --dry-run
   ```
4. **强脑 Revo2 两段式防碰握拳**（自动识别 `0x7E` 左手 / `0x7F` 右手，不依赖串口号顺序）：
   ```bash
   /home/unitree/miniconda3/envs/g1-sdk311/bin/python ~/g1-bringup/deploy_g1_pc2/revo2_fist.py fist
   ```
5. **启动 50 Hz 实机控制器**：
   - **首次无相机联调（强烈建议先跑这个）**：
     ```bash
     /home/unitree/miniconda3/envs/g1-sdk311/bin/python ~/g1-bringup/deploy_g1_pc2/deploy_punch_pc2.py \
       --iface eth0 --policy ~/g1-bringup/deploy_g1_pc2/policy_3700.npz \
       --no-camera --z-comp 0.032 --x-comp 0.055
     ```
     *(若为原装无灵巧手，把 `--z-comp 0.0 --x-comp 0.0`)*
   - **正式 Gemini 335 视觉闭环出拳**（去掉 `--no-camera`，按实球颜色选 `--ball-color red|green|orange|yellow`）：
     ```bash
     /home/unitree/miniconda3/envs/g1-sdk311/bin/python ~/g1-bringup/deploy_g1_pc2/deploy_punch_pc2.py \
       --iface eth0 --policy ~/g1-bringup/deploy_g1_pc2/policy_3700.npz \
       --ball-color red --z-comp 0.032 --x-comp 0.055
     ```
6. **按键与收尾**：
   - 程序先 **3.0 秒平滑拉站姿**（悬空完成 `Init Done`）；
   - 缓慢下放吊绳使双脚着地（**保持保护绳略松弛防摔**）；
   - 按 **`]`**：启用 50 Hz 闭环进入 **`WAIT` 胸前抱架**（先观察 3~5 秒确认站稳）；
   - 按 **`t`**：触发单次定点出拳测试；按 **`v`**：开启/关闭 Gemini 335 视觉自动出拳；按 **`r`**：强制暂停回抱架；
   - **安全退场 / 切阻尼**：安全员扶稳后颈把手，按 **`o`**（或 `Ctrl+C`，脚本均自动发送 1 秒 `kp=0, kd=8` 阻尼帧后安全退出）；最后运行 `revo2_fist.py rest` 张手，吊起机身按遥控器 **`L2 + B`** 再关机。
   - **硬件最高优先级急停**：任何异常直接按实体遥控器 **`L2 + B`**。
