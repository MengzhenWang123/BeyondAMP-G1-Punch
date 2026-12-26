# G1 EDU PC2 实机完整部署手册（`v6.0-final` + Orbbec Gemini 335 + 强脑 Revo 2）

> 本手册基于 2026-12-25 实机全链路联调验证（Unitree G1 EDU 29-DoF `mode_machine=5` + Orbbec Gemini 335 + BrainCo Revo 2 触觉版灵巧手），已纳入全部现场排障与手眼校准结论。

## 1. 部署架构与推荐模型
- **运行位置**：直接运行在 G1 机载 PC2（Jetson Orin NX，`unitree@192.168.123.164`），使用机载预装环境 `/home/unitree/miniconda3/envs/g1-sdk311/bin/python`（含 `unitree_sdk2py` + `cyclonedds` + `bc_stark_sdk` + `pyorbbecsdk` + `numpy` + `opencv`）。
- **通信方式**：纯 **CycloneDDS**（不依赖 ROS 2），走机载内部千兆以太网 `eth0`（PC2 `192.168.123.164` ↔ PC1 `192.168.123.161`，实测 `rt/lowstate` 约 `1073 Hz`）。
- **外部电脑角色**：网线直连仅用于 SSH 启动、传文件与拉取日志，**严禁在 Windows WSL 下直发 50 Hz `rt/lowcmd`**。
- **推荐模型（`v6.0-widebox` 冠军版）**：
  - 首选：**`policy_5100_v60.npz`**（MuJoCo Revo2 原小盒 `100.0%` 3 cm 命中，2.5× 超大盒+滑地+强推搡 `92.5%` 3 cm / `100.0%` 5 cm / `100%` 存活，`WAIT` 倾角 `1.5°`，18 s 偏航 `3.2°`）；
  - 并列温柔备选：**`policy_5200_v60.npz`**（`WAIT` 倾角 `1.1°`，峰值手速 `1.91~2.29 m/s`）；
  - 实机已验证版本：**`policy_4800_v60.npz`**（14 拳实机视觉均值倾角 `1.9°`，中位误差 `2.33 cm`，最准 `1.10 cm`）。
- **推理速度**：脚本顶部已内置 `OPENBLAS_NUM_THREADS=1` / `OMP_NUM_THREADS=1`，将 Orin NX 单步 MLP 推理耗时从 `20.6 ms` 压至 **`0.089 ms`**（提速 230 倍，远低于 50 Hz 的 20 ms 周期）。
- **要不要切原厂步态？——不切！** 运行前必须用 `L2 + R2` 释放原厂 `ai` 主运控（进黄灯调试态），严禁与原厂运控并行。

---

## 2. 实体手柄单键对照表（与固件组合键完全互斥）

程序解析 `rt/lowstate.wireless_remote`（`0x55 0x51` 帧头、上升沿触发，除急停外要求**未按住 `L2`**）：

| 阶段 | 实体手柄按键 | 等价 SSH 键盘 | 作用 |
|---|---|---|---|
| **进调试模式** | **`L2 + B` → `L2 + R2` → `L2 + A` → `L2 + B`** | — | 阻尼 → 释放原厂主运控进**黄灯** → 验证原厂无反应 → 回软阻尼 |
| **启用抱架** | **`START`**（单键） | `]` | 轻兜直立着地后按一下，启用 50 Hz 闭环直立抱架（`WAIT`） |
| **单拳测试** | **`A`**（单键，未按 `L2`） | `t` | 打一记定点直拳 `(44, -10, 24) cm` 并自动收回抱架 |
| **视觉开关** | **`X`**（单键，未按 `L2`） | `v` | 开启 / 关闭 Gemini 335 视觉自动识别出拳 |
| **暂停待机** | **`SELECT`**（单键） | `r` | 关闭视觉触发，强制回到 `WAIT` 胸前抱架 |
| **安全退场/急停** | **`B`**（单键）或 **`L2 + B`**（硬件急停） | `o` / `Ctrl+C` | 立刻发送 1.0 s `kp=0, kd=8` 阻尼帧、保存 50 Hz 日志后安全退出 |

---

## 3. 实机 7 步完整 SOP（含现场排障要点）

### 步骤 0：电脑改静态 IP 与 SSH 登录 PC2
1. 网线直连电脑有线网口（USB 千兆网卡）与 G1 顶部 4/5 号 RJ45 口。
2. Windows 按 `Win + R` 输入 `ncpa.cpl` → 右键对应有线网卡（注意区分 VPN 虚拟网卡）→ 属性 → `IPv4` → 手动配置：
   - IP 地址：`192.168.123.222`
   - 子网掩码：`255.255.255.0`
   - **默认网关 & DNS：全部留空！**（保持 Wi-Fi 正常上外网）
3. SSH 登录 PC2：
   ```powershell
   ping -n 3 192.168.123.164
   ssh unitree@192.168.123.164
   ```
   > **⚠️ 关键**：若终端提示 `ros:foxy(1) noetic(2) ?`，**务必选 `2`（Noetic）回车**！选 `1`（Foxy）可能注入旧版 CycloneDDS 环境变量导致冲突。

### 步骤 1：龙门架悬挂开机 + 停掉开机自启占控服务
1. 锁死龙门架轮子，吊绳系紧 G1 双肩锁扣升至**双脚离地 5~15 cm**。
2. 电池**短按 1 次 + 长按 2 秒**开机；宇树实体遥控器开机并确认连接正常。
3. **⚠️ 每次机器人重启后必做**：停掉开机自启的 `g1-onboard-teleop.service`（该服务默认锁死 `/dev/ttyCH343USB0..1` 双灵巧手串口与 Gemini 335 相机）：
   ```bash
   sudo systemctl stop g1-onboard-teleop.service
   ```

### 步骤 2：手柄切入黄灯调试模式
保持悬空，依次按实体手柄：
**`L2 + B`**（报“进入阻尼模式”）→ **`L2 + R2`**（**头顶亮黄灯**）→ **`L2 + A`**（确认无语音无动作）→ **`L2 + B`**（确认不再报语音、关节保持零力矩软阻尼）。
> *注*：宇树固件下即使已亮黄灯，`MotionSwitcherClient.CheckMode()` 仍可能返回 `{'name': 'ai'}`，以**头灯黄灯 + 按 `L2+B` 无语音 + 腿部力矩 `±0.5 Nm`**为准。

### 步骤 3：Revo 2 三段防碰撞闭环握拳
```bash
cd ~/beyondamp_punch
/home/unitree/miniconda3/envs/g1-sdk311/bin/python revo2_fist.py fist
```
脚本自动探测 `0x7E`（左手）与 `0x7F`（右手），执行「先清拇指 → 四指闭环卷至 `900` → 拇指对掌 → 锁紧拳面」并打印 6 通道最终位置，确认五指全部握紧。

### 步骤 4：启动 `v6.0-widebox` 50 Hz 控制器
```bash
/home/unitree/miniconda3/envs/g1-sdk311/bin/python deploy_punch_pc2.py \
  --policy policy_5100_v60.npz
```
内置默认实机校准参数（无需手敲）：
- `--idle-alpha 1.0`：`v5.9/v6.0` 原生直立护颌（`1.1°~1.5°`），若切回旧版 `v5.8` 需加 `--idle-alpha 0.35 --z-comp 0.025`；
- `--x-comp -0.015 --y-comp 0.0 --z-comp -0.053`：2026-12-25 实车“气球贴拳峰”手眼标定值（精准扣掉 35° 俯视相机拍到 6~8 cm 气球上表面导致的 `+5.3 cm` 高度偏置）；
- `--ball-color red`：默认红球（支持 `red / green / orange / yellow`）；
- **视觉触发盒与训练盒对齐**：原始相机 `X: 38.0~55.5 cm, Y: -28.0~+12.0 cm, Z: 13.0~47.0 cm` → 校准后送入模型 `X: 36.5~54.0 cm, Y: -28.0~+12.0 cm, Z: 7.7~41.7 cm`（完全落在 `v6.0` 训练盒内，且自动滤掉 `< 36.5 cm` 过贴胸口近球）；
- **5 帧稳态防抖（`~0.17 s`、偏差 `< 2.0 cm`）+ 离球 `< 15 cm` 锁靶防手臂遮挡 + 退出自动保存 50 Hz 遥测日志到 `~/beyondamp_punch/logs/run_*.npz`**。

### 步骤 5：正确落地、按 `START` 与视觉打球
1. 悬空等待 3 秒平滑起位完成（终端打印 `[INIT DONE]`）。
2. **⚠️ 落地顺序**：`[INIT DONE]` 此时为开环静态角度、**尚未开启 IMU 平衡**，请先缓慢下放至双脚轻触地面，**保持吊绳轻微兜住机身直立（不要完全放软）**；
3. 就在轻兜直立状态下按手柄 **`START`**，看到机器人平稳进入胸前直立护颌后，**再把吊绳放到自然微松的纯防摔保护状态**；
4. 按 **`A`** 测试 1~2 次定点空拳，确认干脆单拳收手、身体平稳；
5. 按 **`X`** 开启 Gemini 335 视觉打球（终端打印 `[MODE] Vision punching = True`），推荐使用细杆固定或带 5~10 g 小配重的软气球/海绵球，在胸前左/右/高/低大范围移动测试；随时可按 **`SELECT`** 暂停回护颌。

> **换不同尺寸球时的 30 秒重新标定法**：若以后换成更大/更小的球，可在软阻尼下把球贴在右拳拳峰正前方伸到胸口前方，同时读取 `right_fist_in_pelvis` 与相机 `torso_point_to_pelvis`，将差值填入 `--x-comp / --y-comp / --z-comp` 即可。

### 步骤 6：安全退出与松手
1. 扶稳机身并轻拉吊绳，按手柄 **`B`** 或 **`L2 + B`**（或终端 `o` / `Ctrl+C`）。
2. **等待终端打印 `[LOG] Saved ...` 与 `[SAFE DAMPING] Done`** 后再断电（避免正在写日志时断电导致 `.npz` 为 0 KB）。
3. 升起龙门架至双脚离地，松开灵巧手：
   ```bash
   /home/unitree/miniconda3/envs/g1-sdk311/bin/python revo2_fist.py rest
   ```

### 步骤 7：结束任务后切回宇树原厂步态（或直接关机）
- **直接关机**：保持悬空 → 手柄 `L2 + B` → 电池短按 1 次 + 长按 2 秒关机。
- **不关机，切回原厂 `ai` 步态**：
  1. 保持**双脚离地悬空**，确认 `deploy_punch_pc2.py` 已退出且 `rt/lowcmd` 静默 **≥ 2 秒**。
  2. 恢复原厂主运控（二选一）：
     - 网页调试台 `g1-mode-console` 点击 **`exit_damp`**；或
     - 在 PC2 终端执行：
       ```bash
       /home/unitree/miniconda3/envs/g1-sdk311/bin/python -c '
       import time
       from unitree_sdk2py.core.channel import ChannelFactoryInitialize
       from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
       ChannelFactoryInitialize(0, "eth0")
       msc = MotionSwitcherClient(); msc.SetTimeout(5.0); msc.Init()
       print("SelectMode(ai) =", msc.SelectMode("ai"))
       time.sleep(1.0); print("CheckMode =", msc.CheckMode())
       '
       ```
  3. 确认机身恢复橙灯阻尼后，手柄依次按 **`L2 + B`** → **`L2 + UP`**（站立锁定）→ 缓慢下放脚着地 → **`R1 + Y`**（原厂主运控）→ **双击 `START`** 切换站立/行走。
