# G1 EDU PC2 实机完整部署手册（`v5.8-stable` + Orbbec Gemini 335 + 强脑 Revo2）

## 1. 部署架构与模型格式说明
- **运行位置**：直接运行在 G1 机载 PC2（Jetson Orin NX，`unitree@192.168.123.164`），复用机载预装全合一环境 `/home/unitree/miniconda3/envs/g1-sdk311/bin/python`（含 `unitree_sdk2py` + `cyclonedds` + `bc_stark_sdk` + `pyorbbecsdk` + `numpy` + `opencv`）。
- **外部电脑角色**：网线直连 G1 仅用于 SSH 启动与监控，**严禁在 Windows WSL 下直发 50 Hz CycloneDDS `rt/lowcmd`**。
- **模型格式**：`policy_3700.npz` / `policy_4100.npz`（1.2 MB 纯 NumPy 4 层 MLP，数学输出与 `.pt`/`.onnx` 完全等价，Orin NX CPU 单步推理 `< 0.3 ms`，无需编译 `.trt`）。
- **要不要切原厂步态？——不切！** 本策略是完整 29 自由度全身站立+出拳底层控制（发 `rt/lowcmd`），运行前必须用 `L2 + R2` 释放原厂 `ai` 主运控（进黄灯调试态），严禁与原厂常规运控/走跑步态并行，否则双控制器抢电机导致剧烈抖动。

---

## 2. 实体手柄单键对照表（与固件组合键完全互斥）

| 阶段 | 实体手柄按键 | 等价 SSH 键盘 | 作用 |
|---|---|---|---|
| **进调试模式** | **`L2 + B` → `L2 + R2` → `L2 + A` → `L2 + B`** | — | 固件三步验姿：阻尼橙灯 → 释放主运控进黄灯 → 诊断验姿 → 回软阻尼 |
| **启用抱架** | **`START`**（单键） | `]` | 落地确认后按一下，启用 50 Hz `v5.8` 进入 `WAIT` 胸前拳击抱架 |
| **单拳测试** | **`A`**（单键，未按 `L2`） | `t` | 打一记定点直拳 `(44, -10, 24) cm` 并自动收回抱架 |
| **视觉开关** | **`X`**（单键，未按 `L2`） | `v` | 开启 / 关闭 Orbbec Gemini 335 视觉自动识别出拳 |
| **暂停待机** | **`SELECT`**（单键） | `r` | 关闭视觉触发，强制回到 `WAIT` 胸前抱架 |
| **安全退场/急停** | **`B`**（单键）或 **`L2 + B`**（硬件急停） | `o` / `Ctrl+C` | 立刻发送 1 秒 `kp=0, kd=8` 阻尼帧后安全退出（`L2+B` 固件级随时生效） |

---

## 3. 从改 IP 到安全关机的完整 7 步 SOP

### 步骤 0：电脑改静态 IP 与网线直连
1. 网线直连电脑有线网口与 G1 顶部 4 号或 5 号 RJ45 口（预留足够松弛长度）。
2. Windows 按 `Win + R` 输入 `ncpa.cpl` → 右键“以太网” → 属性 → `IPv4` → 手动配置：
   - IP 地址：`192.168.123.222`
   - 子网掩码：`255.255.255.0`
   - **默认网关 & DNS：全部留空！**（保持 Wi-Fi 正常上外网）
3. 电脑终端测试连通：`ping -n 3 192.168.123.164`（延迟 `< 1 ms`）。

### 步骤 1：龙门架悬挂开机
1. 锁死龙门架万向轮，前方清空 `0.5 m`，吊绳系紧 G1 双肩锁扣升至**双脚离地 5~15 cm**。
2. 电池**短按 1 次 + 长按 2 秒**开机；实体遥控器**短按 1 次 + 长按 3 秒**开机（确认右下 `DL` 灯常亮）。
3. 等待约 **1 分钟**，确认机身亮**紫灯（零力矩）**、双 Revo2 手背**绿灯常亮**。

### 步骤 2：手柄切入黄灯调试模式（三步验姿）
保持悬空，依次按实体手柄：
**`L2 + B`**（阻尼橙灯）→ **`L2 + R2`**（黄灯调试态）→ **`L2 + A`**（确认双肘抬起 90°）→ **`L2 + B`**（回软阻尼）。

### 步骤 3：上传代码与模型到 PC2（首次需要）
在电脑 PowerShell 执行（默认密码 `123`）：
```powershell
scp -r deploy_g1_pc2 unitree@192.168.123.164:~/g1-bringup/
scp policy_3700.npz policy_4100.npz unitree@192.168.123.164:~/g1-bringup/deploy_g1_pc2/
ssh unitree@192.168.123.164
```
*(若弹出 `ros:foxy(1) noetic(2) ?` 选 `1` 回车)*

### 步骤 4：PC2 只读体检 + 强脑 Revo2 两段式防碰握拳
```bash
# 1. 只读自检（不发控制指令）
/home/unitree/miniconda3/envs/g1-sdk311/bin/python ~/g1-bringup/deploy_g1_pc2/deploy_punch_pc2.py \
  --iface eth0 --policy ~/g1-bringup/deploy_g1_pc2/policy_3700.npz --dry-run

# 2. 双 Revo2 两段式防碰握拳（自动识别 0x7E 左手 / 0x7F 右手）
/home/unitree/miniconda3/envs/g1-sdk311/bin/python ~/g1-bringup/deploy_g1_pc2/revo2_fist.py fist
```

### 步骤 5：启动 50 Hz 策略（先无相机单拳，再开 Gemini 335 视觉）
1. **首次先跑无相机定点测试**（带 Revo2 补偿 `--z-comp 0.032 --x-comp 0.055`；无灵巧手改 `0.0`）：
   ```bash
   /home/unitree/miniconda3/envs/g1-sdk311/bin/python ~/g1-bringup/deploy_g1_pc2/deploy_punch_pc2.py \
     --iface eth0 --policy ~/g1-bringup/deploy_g1_pc2/policy_3700.npz \
     --no-camera --z-comp 0.032 --x-comp 0.055
   ```
2. 悬空等待 **3 秒平滑拉站姿**完成（终端打印 `[INIT DONE]`）。
3. 缓慢下放吊绳至双脚平稳着地（**保留安全绳略松弛防摔，切勿解绳**），安全员就位。
4. 按手柄 **`START`**（或键盘 `]`）启用 50 Hz 抱架静立，观察 3~5 秒确认平稳。
5. 按手柄 **`A`**（或 `t`）测试单次定点直拳；确认丝滑后按 **`B`**（或 `o`）退出，再去掉 `--no-camera` 加上 `--ball-color red`（按海绵球颜色选）重启，按手柄 **`X`**（或 `v`）开启 **Gemini 335 视觉自动出拳**（按 **`SELECT`** 随时暂停回抱架）。

### 步骤 6：安全退出出拳程序
1. 安全员先扶稳机器人后颈把手并微微拉紧吊绳。
2. 按手柄 **`B`** 或 **`L2 + B`**（或终端按 `o`）：脚本发送 1 秒 `kp=0, kd=8` 软阻尼后退出。
3. 升起龙门架至双脚完全离地，执行张手归位：
   ```bash
   /home/unitree/miniconda3/envs/g1-sdk311/bin/python ~/g1-bringup/deploy_g1_pc2/revo2_fist.py rest
   ```

### 步骤 7：结束任务后——如何切回宇树原厂步态（或直接关机）

- **情况 A：直接关机**
  保持双脚离地悬挂 → 手柄按 **`L2 + B`** 确认阻尼 → 电池**短按 1 次 + 长按 2 秒**关机。

- **情况 B：不关机，切回宇树原厂主运控（`ai` 步态）继续走动/演示**
  1. **前置条件**：机器人**双脚离地悬挂且完全静止**，且我们的 `deploy_punch_pc2.py` 已完全退出（`rt/lowcmd` 静默 **≥ 2 秒**）。
  2. **收回原厂主运控（二选一）**：
     - **方式 1（推荐，用实验室网页调试台 `g1-mode-console`）**：打开 `http://127.0.0.1:8765`，点击 **「恢复原厂主运控并切至阻尼 (`exit_damp`)」**，等待显示「已验证（`owner == ai, FSM == 1` 橙灯阻尼）」。
     - **方式 2（在 PC2 终端执行 1 行官方 RPC 命令）**：
       ```bash
       /home/unitree/miniconda3/envs/g1-sdk311/bin/python -c '
       import time
       from unitree_sdk2py.core.channel import ChannelFactoryInitialize
       from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
       ChannelFactoryInitialize(0, "eth0")
       msc = MotionSwitcherClient(); msc.SetTimeout(5.0); msc.Init()
       print("SelectMode(ai) rc =", msc.SelectMode("ai"))
       time.sleep(1.0)
       print("CheckMode =", msc.CheckMode())
       '
       ```
  3. **用实体手柄起立并进入原厂步态**（确认已切回 `ai` 且机身亮橙灯阻尼后）：
     - **`L2 + B`**（确认橙灯阻尼）→ **`L2 + UP`**（预备姿态深蓝灯）→ 缓慢下放吊绳使双脚着地 → **`R1 + Y`**（三轴腰常规运控，蓝灯）或 **`R2 + A`**（走跑运控）→ **双击 `START`** 切换站立/行走。
