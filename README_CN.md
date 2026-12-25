# ものごころ=MONOGOKORO, Thinks of Things, 物心

[日本語](README.md) | [English](README_EN.md) | **简体中文**

<p align="center">
  <a href="https://www.youtube.com/watch?v=skqLuFOSNOQ"><img src="media/readme/sample_preview.webp" width="480"
       alt="SO-101 从待机姿态出发，从绿色碗里夹起一片薯片，放到近处的盘子上，再回到待机姿态（原速）。点击观看 YouTube 视频" /></a>
</p>

> **试着赋予 AI 身体，\
> 直到物萌生出心。**

## 这是什么

[LeRobot](https://github.com/huggingface/lerobot) 的一个 fork。在 3D 打印的机械臂 SO-101 上，**不改动**地使用
ACT、SmolVLA 这样的策略，在它们**之下**加了几层。

原版的 SO-101 把目标位置写给舵机，舵机里的控制器就一直朝那里出力。被物体挡住也不松劲，所以薯片会碎。
动物不是用大脑做这件事的：脊髓反射像弹簧一样卸力，小脑预先把负载抵消掉。仿照这两者的层，放在了一台
笔记本电脑上。

|                                                                   | 生物               | 这里                                                                                                                   | 周期     |
| ----------------------------------------------------------------- | ------------------ | ---------------------------------------------------------------------------------------------------------------------- | -------- |
| 不经回路就应答接触                                                | 肌肉与组织         | 硅胶指套＋天然橡胶指套                                                                                                 | —        |
| 碰到东西就卸力                                                    | 脊髓反射           | Rust 守护进程，实时线程                                                                                                | 400 Hz   |
| 听到巨响就停一下                                                  | 脑干（惊吓反射）   | 同一个守护进程里读[两个耳朵麦克风](rust/cochlea/README.md)（日文）的线程                                               | 125 Hz   |
| 预先抵消负载                                                      | 小脑               | iGPU 上的 Vulkan，从自己的误差在线学习                                                                                 | 200 Hz   |
| 电池快没电时用 LED 提醒，电量耗尽时回到待机姿态并脱力             | 下丘脑（饥饿）     | 同一个守护进程根据舵机读到的电源电压来判断；[电池和 LED](rust/so101_impedance_ctrl/src/hypothalamus/README.md)（日文） | 1 Hz     |
| 用[双目相机](README_DETAILS_CN.md#wrist-stereo)看，然后决定做什么 | 视网膜＋大脑新皮层 | ACT、SmolVLA（不改动）                                                                                                 | 约 30 Hz |
| 根据以往的结果，选择接下来做什么                                  | 基底神经节         | **实现中。** 目前只有让人停住机械臂的入口（`so101_stop`），还没有做选择的部分                                          | —        |
| 给发生的事打上情绪标记，决定哪些要牢牢记住                        | 杏仁核             | **设计中。** 还没有代码，目前由人在录制时按键打标记                                                                    | —        |
| 把小脑抵消了什么告诉大脑新皮层，睡眠时关上感觉的入口              | 丘脑               | **需求定义中。** 还没有设计，也没有代码                                                                                | —        |

除了位置，策略还输出每个关节的刚性（K）和阻尼（D）。怎么做的、每层为什么放在那里、测了什么、哪些
预测落空了，都在 [README_DETAILS_CN.md](README_DETAILS_CN.md)。

## 直到让机械臂动起来

从这里开始，把组装好的 SO-101 依次走完：遥操作 → 录制 → 训练 → 用训练好的策略驱动。

**这套步骤从头到尾只在一台机器上走通过**（ThinkPad X1 Carbon Gen 13：Core Ultra 7 258V、Arc 140V iGPU、
Ubuntu 26.04、7.4 V 电源；2026-09〜12）。在别的机器上能否走通没有测过。卡住的话，请在
[issue](https://github.com/s-tory/monogokoro/issues) 里写下卡在哪一步、输出了什么。

所有命令都假定在仓库根目录、已经 `conda activate monogokoro` 的终端里执行（环境在第 1 步建立）。

### 0. 需要什么

- **SO-101 的主臂和从臂。** 组装见上游的 [SO-101 页面](https://huggingface.co/docs/lerobot/so101)。
  舵机用 5 V/7.4 V 版。12 V 版在这里没有试过。
- **电源：稳压 5 V、6 A 以上、5.5×2.1 mm 内正外负插头。** 用随附的 5 V 4 A 适配器，本 fork 的默认设置
  会让舵机电源塌陷 833 ms，手臂随之下垂（329 秒一次，2026-09-14）。换成 6.2 A 的适配器（`LTE36ES-S1-301`）
  后，同样条件下 233 秒里一次也没有。只需换个插头。
  - **默认刚性（K）是在 7.4 V 下定的。** 给舵机的指令是相对电源电压的比例，所以在 5 V 下同样的 K 出力约为
    2/3（推导值）。5 V 下的手感没有确认过。如果觉得软，原因就在这里。
  - 要用 7.4 V → [自制 7.4 V 电源](README_DETAILS_CN.md#自制-74-v-电源)。需要焊接。
- **一台 Linux 电脑，GPU 驱动在 Linux 内核之内（in-tree）：原则上就是 Intel 或 AMD。** 第 7 步换成实时
  （PREEMPT_RT）内核后，从内核外插进来的驱动（NVIDIA 的，经 DKMS）加载不了。在这台机器上确实没能加载。
  Intel（`xe`）通过了。AMD（`amdgpu`）是 in-tree 的，应该能通过，但这里没有试过。小脑就跑在这块 GPU 上。
- **相机。** 几台、什么型号都行。这台机器在手腕上装了 2 台 USB 相机（InnoMaker U20CAM-1080P，640x360）。
  接 2 台以上时，用 `by-path` 而不是编号来指定（[AGENT_GUIDE §4.5](AGENT_GUIDE.md#4-so-101-end-to-end-cheat-sheet)）。
- **柔软的指尖**（可选）。夹爪两边的爪上，套一层 2 mm 厚的硅胶指套，外面再套一层天然橡胶指套。默认刚性是
  在套着它们的状态下定的。只用硅胶的话两周就裂了（[详细](README_DETAILS_CN.md#指尖的硅胶两周就裂开了)）。

### 1. 搭建 Python 环境

Intel 的 GPU 就照 [`SETUP_XPU.md`](SETUP_XPU.md)（英文）做，会得到 conda 环境 `monogokoro`。其他 GPU 见
[AGENT_GUIDE §4.1](AGENT_GUIDE.md#4-so-101-end-to-end-cheat-sheet)。两种情况都需要 `feetech` 这个附加依赖
（舵机的 SDK）。

**走通的标志：** `SETUP_XPU.md` 的第 6 步输出 `True`；`lerobot-find-port` 能启动。

### 2. 确定端口、给电机编号、标定

**这一步要在守护进程之前做。** 守护进程会独占从臂的串口，它运行期间无法标定。之后再标定时，先
`sudo systemctl stop so101-impedance`。

1. 找每条臂的端口：`lerobot-find-port`。找到后用 `ls -l /dev/serial/by-id/` 记下同一个适配器的 `by-id`
   名字，之后都用它。`/dev/ttyACM0` 和 `1` 会按插入顺序互换（2026-09-25 在这台机器上换过）。
2. 给电机编号（每条臂一次；步骤与上游相同，会提示你一次只接一个电机）：

   ```bash
   lerobot-setup-motors --robot.type=so101_follower --robot.port=<从臂端口>
   lerobot-setup-motors --teleop.type=so101_leader --teleop.port=<主臂端口>
   ```

3. 标定。**从臂也用原版的 `so101_follower` 标定**（本 fork 的机器人类型还没有自己的标定）。把关节放在活动
   范围的中间按 ENTER，然后把所有关节从一端动到另一端。`wrist_roll` 两个方向都转到停住为止（不停就转一圈）。
   之后一直用同一个 `--robot.id`：

   ```bash
   lerobot-calibrate --robot.type=so101_follower --robot.port=<从臂端口> --robot.id=my_follower
   lerobot-calibrate --teleop.type=so101_leader --teleop.port=<主臂端口> --teleop.id=my_leader
   ```

4. 把从臂的标定文件复制到本 fork 的机器人类型读取的位置：

   ```bash
   C=~/.cache/huggingface/lerobot/calibration/robots
   mkdir -p $C/so101_impedance_follower
   cp $C/so_follower/my_follower.json $C/so101_impedance_follower/my_follower.json
   ```

**走通的标志：** `$C/so101_impedance_follower/my_follower.json` 存在。忘了这一步的话，第 6 步连接时会停下，
并原样打印这几条命令。

### 3. 构建守护进程

反射和小脑不是 Python，而是一个 Rust 守护进程，单独构建。需要：Rust（`cargo`）、着色器编译器 `glslc`、
Vulkan 驱动。Ubuntu 上：

```bash
sudo apt install glslc mesa-vulkan-drivers
sudo usermod -aG dialout $USER        # 打开串口的权限；执行后重新登录
cd rust/so101_impedance_ctrl && cargo build --release && cd -
```

**走通的标志：** 出现 `rust/so101_impedance_ctrl/target/release/so101_impedance_ctrl`。

### 4. 把 systemd 单元改成你的机器的，然后装上

守护进程以 systemd 单元运行。实时权限由单元授予，所以重新构建也不会丢。
[`so101-impedance.service`](rust/so101_impedance_ctrl/so101-impedance.service) **里写的是这台机器的值，
原样用不了。** 复制一份来改：

```bash
cp rust/so101_impedance_ctrl/so101-impedance.service /tmp/so101-impedance.service
```

要改的地方：

| 什么                   | 在哪                                                | 改成                                                             |
| ---------------------- | --------------------------------------------------- | ---------------------------------------------------------------- |
| 用户                   | `User=`                                             | 你的用户名                                                       |
| 仓库位置               | 所有 `/home/s-tory/git/monogokoro`                  | 你 clone 的位置                                                  |
| 从臂端口               | `--port`（`ExecStart=` 和 `ExecStopPost=` 两处）    | 第 2 步记下的 `/dev/serial/by-id/...`                            |
| 适配器拔掉就停止的设置 | `BindsTo=` 和 `After=`                              | `systemd-escape -p --suffix=device /dev/serial/by-id/...` 的输出 |
| 小脑权重的保存位置     | `--cerebellum-weights` 和 `EnvironmentFile=` 的路径 | 你的 home；先建好目录（`mkdir -p ~/.local/share/so101`）         |

可以不改的地方，以及原因：

- `--cpu-core 3` 和 `--cerebellum-cpu-core 1`：只是指定 CPU 核。在第 7 步隔离核心之前，它们只是绑定的位置。
  核心少于 4 个的电脑要改。
- `--joint-pwm-max ...,40`：夹爪闭合方向的出力上限。是在找不压碎薯片的值的过程中的**试验值**。
- `SO101_SUPERPOSE_ARGS`：把目标的突然跳变抹平的设置。阈值取自**这台机器上的 48 条演示**，所以换一条臂
  就要重新取（取法见单元里的注释）。要关掉，就在 `EnvironmentFile=` 指向的文件里写一行空的
  `SO101_SUPERPOSE_ARGS=`。

装上：

```bash
sudo install -m 0644 /tmp/so101-impedance.service /etc/systemd/system/
sudo systemctl daemon-reload
```

它不会开机自启，这是故意的。

### 5. 启动，用手确认

**只在能看着机械臂的时候启动。** 一停止，所有关节都会放松，手臂会掉下来，所以停止前先把手臂折好或用手托住。

```bash
sudo systemctl start so101-impedance
journalctl -u so101-impedance -f
```

**走通的标志**（日志里的行）：

- `control loop: pinned to CPU core 3`
- `cerebellum running on ...`：小脑在 GPU 上跑着。如果出现的是 `cerebellum unavailable`，那就是只靠反射在跑。
  这样下去，手腕（`wrist_flex`）被往上推之后就停在那里回不来（默认的 K=1.3 是在小脑开着时定的，2026-09-17）。
  要么修好它，要么在 `config_so101_impedance_follower.py` 的 `default_k` 里把 wrist_flex 提到 2.0。
- `control loop: failed to set SCHED_FIFO ...` 这条 WARN，在第 7 步之前不用管。

在另一个终端看遥测：

```bash
python examples/check_so101_impedance.py --shm-name so101_impedance
```

这个模式什么都不写，所以手臂保持放松。用手一个一个地动关节，看表里的位置是否跟着变、通信错误是否没有增加。
Ctrl-C 结束。

### 6. 遥操作

用手动主臂，从臂就跟着动。主臂是关掉力矩的位置传感器，不会有力反馈回来。

```bash
lerobot-teleoperate \
  --robot.type=so101_impedance_follower --robot.shm_name=so101_impedance --robot.id=my_follower \
  --teleop.type=so101_leader --teleop.port=<主臂的 by-id> --teleop.id=my_leader \
  --robot.cameras="{ wrist_left:  {type: opencv, index_or_path: <左相机的 by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG},
                    wrist_right: {type: opencv, index_or_path: <右相机的 by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG}}" \
  --display_data=true
```

**走通的标志：** 刚启动时，从臂**慢慢地**向主臂的姿态靠过去（每秒最多 10°，离得远就要几秒），追上之后就一直
跟着。推它会卸力，松手会回来。只有 1 台相机的话删掉 `wrist_right` 那一行，没有相机就把 `--robot.cameras` 整个删掉。by-path 用 `ls -l /dev/v4l/by-path/` 查看。

### 7. 实时内核（可以往后放）

到这里为止，没有实时也能动。守护进程拿不到优先级，打一条警告而已。不过这台机器上的测量和录制全都是在实时
内核上做的。没有实时的话手感和录制会怎样变化，没有测过。所以建议在录制之前装上。

步骤见 [`PREEMPT_RT.md`](rust/so101_impedance_ctrl/PREEMPT_RT.md)（英文）：装实时内核，用启动参数隔离一个
CPU 核。**只写 `isolcpus`、`nohz_full`、`rcu_nocbs` 这三个的话，这台机器在启动约 6 秒后就卡死了**（在核 2 上）。
那份步骤里有连设备中断也一起赶走的写法。如第 0 步所说，驱动不在 in-tree 的 GPU，在这个内核上用不了。

**走通的标志：** 守护进程的日志里出现 `control loop: acquired SCHED_FIFO priority 99`。

### 8. 录制

```bash
lerobot-record \
  --robot.type=so101_impedance_follower --robot.shm_name=so101_impedance --robot.id=my_follower \
  --teleop.type=so101_leader --teleop.port=<主臂的 by-id> --teleop.id=my_leader \
  --robot.cameras="{ wrist_left:  {type: opencv, index_or_path: <左相机的 by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG},
                    wrist_right: {type: opencv, index_or_path: <右相机的 by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG}}" \
  --dataset.repo_id=<名字>/my_task --dataset.single_task="<用一句话写任务>" \
  --dataset.num_episodes=50 --dataset.episode_time_s=120 --dataset.reset_time_s=15 \
  --dataset.push_to_hub=false --display_data=true
```

- 每个回合用一个说明结果的键结束：`g`＝成功了，`b`＝差点出错、救回来了，`x`＝放弃了，`n` 或 →＝普通。
  `r` 或 ←＝重录，`q` 或 Esc＝结束。含义和理由见
  [AGENT_GUIDE §5.5](AGENT_GUIDE.md#55-end-every-episode-on-a-key-that-says-how-it-went)。
- **保存的名字会加上日期时间**：形如 `~/.cache/huggingface/lerobot/<名字>/my_task_20260925_103910`。训练时
  用这个加了时间的名字。
- 录多少条、怎么录见 [AGENT_GUIDE §5](AGENT_GUIDE.md#5-data-collection-tips-beginner--reliable-policy)。
  这台机器录的是夹起一片薯片放到盘子上，50 个回合，共 28.6 分钟（2026-09-25）。

记录的列除了关节位置，还有电流、给舵机的指令、小脑的贡献量、电源电压（状态 26 列），以及每个关节的 K 和 D
（动作 20 列）。遥操作录下的 K 和 D 就是配置里的默认值（[原因和局限](README_DETAILS_CN.md#演示不给出策略以下各层的标签)）。

### 9. 训练

在 iGPU 上训练时**停掉守护进程**（`sudo systemctl stop so101-impedance`）。小脑和训练会争抢 GPU 唯一的
那条队列。

```bash
lerobot-train \
  --dataset.repo_id=<名字>/my_task_<日期时间> \
  --policy.type=act --policy.device=xpu --policy.push_to_hub=false \
  --batch_size=8 --steps=<5 个 epoch 的量> --save_freq=<1 个 epoch 的量> \
  --output_dir=outputs/train/act_my_task
```

`xpu` 指 Intel 的 GPU。在 AMD 的 GPU 上训练，这里没有做过。

- **步数要算出来。** 1 个 epoch ＝ 总帧数 ÷ batch。总帧数是数据集 `meta/info.json` 里的 `total_frames`。这台
  机器的 50 个回合共 51564 帧，用 `--dataset.drop_salience='["x"]'` 去掉标了 `x` 的 2 个后是 50146，batch 8
  时 1 个 epoch 是 6269 步，5 个 epoch 是 31345 步。训练几个 epoch 见
  [AGENT_GUIDE §7](AGENT_GUIDE.md#7-how-long-should-i-train)。
- **要多久：** 在这台机器的 iGPU 上 1 步 1.56 秒（batch 8，测了 200 步，2026-09-25）。31345 步约 13.6 小时
  （乘出来的）。
- **iGPU 内存：** ACT 在 batch 8 时约 3 GiB（`0.29·B + 0.6 GiB`，2 台相机 640x360，2026-09-07）。在 iGPU 上
  跑更大的策略时，训练的 OOM 会把桌面一起搞崩。防法见 [`SETUP_XPU.md`](SETUP_XPU.md) 的 OOM 一节。

**走通的标志：** `outputs/train/act_my_task/checkpoints/` 里每个 epoch 多一个检查点。

### 10. 用训练好的策略驱动

重新启动守护进程，然后：

```bash
lerobot-rollout --strategy.type=episodic \
  --robot.type=so101_impedance_follower --robot.shm_name=so101_impedance --robot.id=my_follower \
  --robot.cameras="{ wrist_left:  {type: opencv, index_or_path: <左相机的 by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG},
                    wrist_right: {type: opencv, index_or_path: <右相机的 by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG}}" \
  --policy.path=outputs/train/act_my_task/checkpoints/<步数>/pretrained_model \
  --dataset.repo_id=<名字>/rollout_my_task --dataset.single_task="<与训练时相同的那句话>" \
  --dataset.num_episodes=5 --dataset.episode_time_s=120 --dataset.reset_time_s=20 \
  --dataset.push_to_hub=false --display_data=true
```

- 相机的名字和设置与录制时相同。策略按这些名字接收图像。
- 数据集名以 `rollout_` 开头（`eval_` 会被拒绝）。
- **在能用键盘的终端里启动。** 用和录制相同的键（g/b/x/→）给每个回合打判定，这就是成绩。

**这台机器上的结果：** 同一个 ACT 检查点（5 个 epoch），2026-09-28 在 5 个回合里有 3 个把薯片送到了盘子上，
2026-12-09 的 4 个回合全部失败。差别在哪里还没有区分出来。2026-09-28 的主要失败是把薯片夹碎。

### 改用 SmolVLA 的话

代替 ACT，SmolVLA 也在这台机器的实机上动起来了（2026-12-08）。只写和 ACT 不同的地方。

- 训练从预训练好的 `--policy.path=lerobot/smolvla_base` 开始（不写 `--policy.type`；第一次会下载约 900 MB）。
- smolvla_base 用 `camera1`、`camera2` 这样的名字接收相机，所以训练和实机都要加上改名：`--rename_map='{"observation.images.wrist_left":"observation.images.camera1","observation.images.wrist_right":"observation.images.camera2"}'`。
  **实机上也不能省。** rollout 会用这个参数的值覆盖检查点里保存的改名。
- 这台机器用的是 batch 64、20000 步。batch 64 时 XPU 内存约 14.6 GiB，速度每秒 8.4 个样本，20000 步约
  42 小时（乘出来的，2026-12-01）。
- 一次推理约 200 ms（ACT 是 33〜57 ms），比守护进程的看门狗（75 ms）长。这期间由从臂的 `hold_last_action_ms`
  （默认 500 ms）一直保持上一条指令。用默认值即可。
- **结果：** 用 20000 步的检查点，同步推理 5 个回合里 0 个、`--inference.type=rtc`（异步＋实时分块）5 个回合里
  1 个把薯片送到了盘子上。两者都有 3 个回合把薯片夹碎了（2026-12-08）。

## 已知限制

正文在 [README_DETAILS_CN.md](README_DETAILS_CN.md#已知限制)。

- [脑桥核的上下文尚未在实机上验证](README_DETAILS_CN.md#脑桥核的上下文尚未在实机上验证)
- [小脑的下垂数值已重做](README_DETAILS_CN.md#小脑的下垂数值已重做)
- [前馈没有收敛而是衰减了](README_DETAILS_CN.md#前馈没有收敛而是衰减了)
- [指尖的硅胶两周就裂开了](README_DETAILS_CN.md#指尖的硅胶两周就裂开了)
- [能学到什么由苔藓纤维决定](README_DETAILS_CN.md#能学到什么由苔藓纤维决定)
- [演示不给出策略以下各层的标签](README_DETAILS_CN.md#演示不给出策略以下各层的标签)
- [随附的电源在默认设置下就会塌陷](README_DETAILS_CN.md#随附的电源在默认设置下就会塌陷)
- [通信错误的真正原因是电源](README_DETAILS_CN.md#通信错误的真正原因是电源)
- [换电源之后塌陷没有全部消失](README_DETAILS_CN.md#换电源之后塌陷没有全部消失)
- [单周期的 bit0 换 5 V 电源后还在，到 7.4 V 消失了](README_DETAILS_CN.md#单周期的-bit0-换-5-v-电源后还在到-74-v-消失了)
- [交互式标定尚未实现](README_DETAILS_CN.md#交互式标定尚未实现)
- [iGPU 训练的 OOM 会把桌面搞崩](README_DETAILS_CN.md#igpu-训练的-oom-会把桌面搞崩)
- 给舵机的指令是 PWM 占空比，不是力。STS3215 没有主机可以流式写入的力矩指令。

## 上游

这里没写到的部分都是原样的上游 LeRobot。其他机器人、策略、数据集、脚本也能用，上游的
[文档](https://huggingface.co/docs/lerobot) 可以直接适用。LeRobot 的一般用法（怎么选策略、训练多久、在仿真里
评估）见 [`AGENT_GUIDE.md`](AGENT_GUIDE.md)（英文）。

```bibtex
@misc{cadene2024lerobot,
    author = {Cadene, Remi and Alibert, Simon and Soare, Alexander and Gallouedec, Quentin and Zouitine, Adil and Palma, Steven and Kooijmans, Pepijn and Aractingi, Michel and Shukor, Mustafa and Aubakirova, Dana and Russi, Martino and Capuano, Francesco and Pascale, Caroline and Choghari, Jade and Moss, Jess and Wolf, Thomas},
    title = {LeRobot: State-of-the-art Machine Learning for Real-World Robotics in Pytorch},
    howpublished = "\url{https://github.com/huggingface/lerobot}",
    year = {2024}
}
```

与上游一样采用 Apache 2.0。见 [LICENSE](LICENSE)。
