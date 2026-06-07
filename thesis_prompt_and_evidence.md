# Robomimic 项目证据总结与论文写作提示词

本文档只依据当前工作树中的代码、配置、日志和 JSON 结果整理，不把口头描述当作结论。

## 1. 仓库完成的主要工作

项目在 `robomimic/` 子仓库内完成了基于 robomimic + robosuite 的视觉模仿学习鲁棒性实验，覆盖 Lift、Can、Square 三个任务。

当前仓库能被证据支持的工作链路是：

1. 使用 robomimic 的 BC 系列视觉策略训练三个任务的 clean baseline。
2. 用自定义 `run_robustness_eval.py` 在策略输入图像上施加 color、noise、occlusion 三类视觉扰动，并保存 50 次 rollout 的成功率 JSON 与部分 mp4。
3. 新增训练期 `RobustVisionRandomizer`，在 clean checkpoint 基础上继续训练/微调，使策略在扰动评估下成功率提高。
4. 保存了中间扰动强度校准结果、最终 baseline 扰动评估结果、以及 robust model 的扰动评估结果。

需要严谨说明：当前结果目录没有看到 CQL、IQL、BCQ 等其他算法在三个任务上的完整训练结果。可以说“Lift 使用普通视觉 BC；Can/Square 使用 BC-RNN-GMM 视觉策略”，但不要在论文里声称已经系统比较了 robomimic 中所有离线算法，除非还有仓库外结果。

## 2. 关键代码和配置位置

### 2.1 数据与训练产物

- 数据集：`robomimic/datasets/lift/ph/image_v15.hdf5`、`robomimic/datasets/can/ph/image_v15.hdf5`、`robomimic/datasets/square/ph/image_v15.hdf5`。
- clean / robust 训练产物：`robomimic/bc_trained_models/`。
- 扰动评估结果：`robomimic/robustness_results/`。
- 50 次 rollout 主结果：
  - baseline 扰动：`robomimic/robustness_results/final/`
  - Lift 更强扰动 baseline：`robomimic/robustness_results/baseline_profile_20260607/lift/`
  - robust 模型评估：`robomimic/robustness_results/robust_eval_20260607/`

### 2.2 clean baseline 模板与训练配置

| 任务 | 当前训练产物 | 模型类型 | 关键配置证据 |
|---|---|---|---|
| Lift | `bc_trained_models/bc_lift_clean/20260603153734/` | 普通 BC 视觉策略，非 RNN，非 GMM | 模板 `robomimic/exps/templates/bc-vision-clean.json`：BC、seq_length=1、batch_size=512、num_epochs=100、RGB obs 为 `agentview_image` 和 `robot0_eye_in_hand_image`，无 obs randomizer。 |
| Can | `bc_trained_models/bc_rnn_gmm_can_clean333/20260604201312/` | BC-RNN-GMM 视觉策略 | 模板 `robomimic/exps/templates/bc-rnn-gmm-vision-clean.json`：rollout n=50/horizon=400，seq_length=10，batch_size=16，VisualCore=ResNet18Conv+SpatialSoftmax，CropRandomizer 76x76，GMM 5 modes，LSTM hidden_dim=1000。 |
| Square | `bc_trained_models/bc_rnn_gmm_square_clean333/20260604201339/` | BC-RNN-GMM 视觉策略 | 与 Can 同一 clean RNN-GMM 视觉模板，数据集换为 Square。 |

训练产物的 `config.json` 进一步确认：

- Lift clean：`train.data = datasets/lift/ph/image_v15.hdf5`，`algo_name=bc`，batch_size=512，num_epochs=100，rollout.enabled=false，RGB randomizer=null。
- Can clean：`train.data = datasets/can/ph/image_v15.hdf5`，batch_size=16，num_epochs=200，seq_length=10，rollout.enabled=true，GMM enabled，RNN enabled，CropRandomizer 76x76。
- Square clean：`train.data = datasets/square/ph/image_v15.hdf5`，配置与 Can clean 同型。

### 2.3 扰动评估实现

扰动评估脚本是 `robomimic/robomimic/scripts/run_robustness_eval.py`。

核心证据：

- 支持扰动类型：`CORRUPTION_TYPES = ("clean", "color", "noise", "occlusion")`。
- 默认图像键：`agentview_image`、`robot0_eye_in_hand_image`。
- task-specific 扰动 profile：
  - `default`：brightness/contrast/saturation 0.97-1.03，hue -0.005-0.005，noise_std=10，occlusion_size=12，occlusion_value=128。
  - `lift`：color 范围加大到 0.85-1.15，hue -0.03-0.03，noise_std=25，occlusion_size=11，occlusion_value=0。
  - `square`：color 范围 0.95-1.05，hue -0.01-0.01，noise/occlusion 保持默认。
- `VisualCorruptor` 在每个 episode 开始时固定 color 参数或 occlusion 位置；noise 每帧重新采样。
- `rollout()` 在每一步将扰动后的 observation 传给 policy，但环境本身仍使用原始状态推进，因此评估的是视觉输入扰动对策略的影响。
- 输出 JSON 字段包括 `agent`、`corruption`、`corruption_settings`、`n_rollouts`、`horizon`、`average_stats`、逐条 `rollouts`。

测试证据：

- `tests/test_robustness_eval.py` 检查 clean 不改值，color 在同一 episode 内固定且双相机共享，noise 改变每帧/每相机，occlusion 每相机固定，视频帧保持 84x84 双视角横向拼接，并检查 default/lift/square profile 参数。

### 2.4 鲁棒性增强实现

训练期增强代码是 `robomimic/robomimic/models/obs_core.py` 中新增的 `RobustVisionRandomizer`。

核心机制：

- 输入是 CHW、值域 [0, 1] 的 RGB tensor，保持 shape 不变，无可训练参数。
- 默认概率：clean/color/noise/occlusion = 0.4/0.2/0.2/0.2；实际 robust 模板使用 clean_prob=0.5，三种扰动各 1/6。
- `_sample_corruption()` 每个样本/序列组采样一种增强。
- `_apply_color()` 用 torchvision 调亮度、对比度、饱和度、色相。
- `_apply_noise()` 加 Gaussian noise，并支持 `noise_std_range` 随机采样。
- `_apply_occlusion()` 采样方形遮挡位置和大小，并支持 `occlusion_value_range`。
- eval 模式下继承 `Randomizer.forward_in()` 的行为，不进行增强，因此评估时不主动扰动模型内部输入。

为了支持 robust + crop 串联，`robomimic/robomimic/models/obs_nets.py` 已支持 `obs_randomizer_class` 和 `obs_randomizer_kwargs` 为 list，并用 `nn.ModuleList` 顺序执行 `forward_in`、逆序执行 `forward_out`。这使 Can/Square 的 robust 配置可以先执行 `RobustVisionRandomizer`，再执行原 clean 配置中的 `CropRandomizer`。

测试证据：

- `tests/test_robust_vision_randomizer.py` 检查 eval 模式 identity、训练模式保持 shape/range、occlusion 在序列内固定、noise_std_range 和 occlusion_value_range 生效。

### 2.5 robust 训练模板

| 任务 | robust 训练产物 | 初始化 checkpoint | robust 配置 |
|---|---|---|---|
| Lift | `bc_trained_models/bc_lift_robust_randomizer/20260606151435/` | `bc_lift_clean/20260603153734/last.pth` | `bc-vision-robust-lift.json`，60 epochs，lr=3e-5，RobustVisionRandomizer，clean_prob=0.5，三扰动各 1/6，color 0.85-1.15，noise range 0-25/255，occlusion size 8-14，value range 0-0.5。 |
| Can | `bc_trained_models/bc_rnn_gmm_can_robust_randomizer/20260606151519/` | `bc_rnn_gmm_can_clean333/.../model_epoch_50_image_v15_success_0.82.pth` | `bc-rnn-gmm-vision-robust-can.json`，60 epochs，lr=3e-5，RobustVisionRandomizer + CropRandomizer 串联。 |
| Square | `bc_trained_models/bc_rnn_gmm_square_robust_randomizer/20260606152737/` | `bc_rnn_gmm_square_clean333/20260604201339/last.pth` | `bc-rnn-gmm-vision-robust-square.json`，配置同 Can robust。 |

robust 训练日志都显示训练到 epoch 60 并 `finished run successfully!`，且每 10 epoch 保存 checkpoint。

## 3. 成功率结果

所有下表的成功率都来自当前仓库 JSON 或训练日志/保存文件名。JSON 结果均为 50 次 rollout，horizon=400；训练日志中的 Can/Square clean 成功率来自 clean 训练阶段每 10 epoch 的 rollout。

### 3.1 clean baseline 成功率

| 任务 | clean baseline 成功率 | 证据 |
|---|---:|---|
| Lift | 0.94 | `robustness_results/baseline_profile_20260607/lift/clean.json`，50 rollouts，47/50 成功。 |
| Can | 0.82 | `bc_rnn_gmm_can_clean333` 训练日志 epoch 50，checkpoint 文件名 `model_epoch_50_image_v15_success_0.82.pth`。 |
| Square | 0.74 | `bc_rnn_gmm_square_clean333` 训练日志 epoch 200，checkpoint 文件名 `model_epoch_200_image_v15_success_0.74.pth`；当前目录中该具体 checkpoint 文件似乎已不保留，但日志与评估 JSON 引用了该路径。 |

### 3.2 baseline 在扰动下的成功率下降

| 任务 | clean | color | noise | occlusion | 说明 |
|---|---:|---:|---:|---:|---|
| Lift，默认 `final/lift` | 0.94 | 0.94 | 0.96 | 0.94 | 默认扰动没有造成下降，不能用这组支持“Lift 下降”。 |
| Lift，`baseline_profile_20260607/lift` 强扰动 | 0.94 | 0.82 | 0.70 | 0.56 | 使用 lift profile 后下降明显：color -0.12，noise -0.24，occlusion -0.38。 |
| Can，`final/can` | 0.82 | 0.64 | 0.52 | 0.56 | 扰动下降：color -0.18，noise -0.30，occlusion -0.26。 |
| Square，`final/square` default | 0.74 | 0.70 | 0.62 | 0.48 | 扰动下降：color -0.04，noise -0.12，occlusion -0.26。 |
| Square，matching color profile | 0.74 | 0.48 | - | - | `baseline_profile_20260607/square/color.json` 使用 square profile 后 color 下降 -0.26。 |

### 3.3 robust_randomizer 后的成功率提升

| 任务 | 对比扰动 | baseline | robust | 提升 |
|---|---|---:|---:|---:|
| Lift | clean | 0.94 | 1.00 | +0.06 |
| Lift | color，lift profile | 0.82 | 0.98 | +0.16 |
| Lift | noise，lift profile | 0.70 | 1.00 | +0.30 |
| Lift | occlusion，lift profile | 0.56 | 0.98 | +0.42 |
| Can | clean | 0.82 | 0.90 | +0.08 |
| Can | color | 0.64 | 0.90 | +0.26 |
| Can | noise | 0.52 | 0.86 | +0.34 |
| Can | occlusion | 0.56 | 0.82 | +0.26 |
| Square | clean | 0.74 | 0.74 | +0.00 |
| Square | color，square profile | 0.48 | 0.76 | +0.28 |
| Square | noise | 0.62 | 0.70 | +0.08 |
| Square | occlusion | 0.48 | 0.56 | +0.08 |

平均三类扰动成功率：

- Lift：baseline 0.693，robust 0.987，提升约 +0.293。
- Can：baseline 0.573，robust 0.860，提升约 +0.287。
- Square：使用 matching color profile 时 baseline 0.527，robust 0.673，提升约 +0.147。

## 4. 论文写作时必须避免的过度表述

1. 不要说“所有 baseline 算法都完成比较”。当前可证据支持的是 Lift 的普通 BC 视觉策略，以及 Can/Square 的 BC-RNN-GMM 视觉策略。
2. 不要说 `final/lift` 默认扰动导致 Lift 成功率下降；它没有。应说明经过 calibration 后使用 `lift` profile 才观察到明显下降。
3. Square clean 的 `model_epoch_200_image_v15_success_0.74.pth` 被日志和 JSON 引用，但当前 `bc_trained_models/bc_rnn_gmm_square_clean333/20260604201339/models/` 目录未保留该文件；论文可引用结果 JSON 和日志，不要声称该文件当前仍存在。
4. robust 训练不是完全从零训练，而是从 clean checkpoint 继续训练/微调，并在训练输入端加入 `RobustVisionRandomizer`。
5. 评估扰动只作用于 policy observation，不改变环境动力学或物体状态。

## 5. 可直接给 GPT 撰写毕业论文的提示词

你是一名机器人学习、模仿学习和鲁棒性评估方向的毕业论文写作助手。请基于我提供的“仓库证据总结”撰写一篇本科/硕士毕业论文初稿，题目可围绕“基于 robomimic 的视觉模仿学习策略在视觉扰动下的鲁棒性增强研究”。写作必须严谨，不得编造未在证据中出现的实验或结果。

请按以下事实展开：

1. 项目基于 robomimic 和 robosuite，使用视觉观察训练机器人操作策略，任务包括 Lift、Can、Square。数据集路径分别是 `datasets/lift/ph/image_v15.hdf5`、`datasets/can/ph/image_v15.hdf5`、`datasets/square/ph/image_v15.hdf5`。观察包含低维机械臂状态 `robot0_eef_pos`、`robot0_eef_quat`、`robot0_gripper_qpos`，以及两个 RGB 视角 `agentview_image`、`robot0_eye_in_hand_image`。
2. clean baseline：Lift 使用普通 BC 视觉策略，非 RNN/GMM，batch_size=512，seq_length=1，num_epochs=100，无 observation randomizer；Can 和 Square 使用 BC-RNN-GMM 视觉策略，VisualCore=ResNet18Conv+SpatialSoftmax，CropRandomizer 76x76，LSTM hidden_dim=1000、2 层，GMM 5 modes，batch_size=16，seq_length=10，num_epochs=200，训练时每 10 epoch 做 50 次 rollout。
3. clean baseline 成功率：Lift=0.94（50 rollouts，47/50），Can=0.82（训练日志 epoch 50），Square=0.74（训练日志 epoch 200）。
4. 自定义扰动评估脚本为 `robomimic/scripts/run_robustness_eval.py`，支持 clean/color/noise/occlusion。扰动只作用于传给策略的视觉 observation，不改变环境。color 改变亮度、对比度、饱和度和色相；noise 加高斯噪声；occlusion 添加固定位置方形遮挡。输出 JSON 记录 `agent`、`corruption_settings`、`n_rollouts=50`、`horizon=400`、`average_stats.Success_Rate` 和逐条 rollout。
5. baseline 扰动下降结果：Can 在 color/noise/occlusion 下成功率分别为 0.64/0.52/0.56，相比 clean 0.82 下降 0.18/0.30/0.26。Square 在默认扰动下 color/noise/occlusion 为 0.70/0.62/0.48，相比 clean 0.74 下降 0.04/0.12/0.26；在 square profile 更强 color 下为 0.48，下降 0.26。Lift 默认扰动没有明显下降，但使用 lift profile 后 clean/color/noise/occlusion 为 0.94/0.82/0.70/0.56，下降 0.12/0.24/0.38。
6. 创新/改进方法是训练期鲁棒视觉随机化 `RobustVisionRandomizer`，实现于 `robomimic/models/obs_core.py`。它在训练输入图像上随机选择 clean、color、noise、occlusion 之一，实际 robust 模板中 clean_prob=0.5，三类扰动各 1/6；颜色范围 0.85-1.15、hue -0.03-0.03，noise_std 支持 0 到 25/255，occlusion size 8-14，遮挡值 0-0.5。该模块保持输入 shape 不变，无可训练参数，eval 模式不主动扰动。`obs_nets.py` 支持多个 randomizer 串联，因此 Can/Square robust 训练使用 `RobustVisionRandomizer + CropRandomizer`。
7. robust 训练不是从零训练，而是从 clean checkpoint 微调：Lift 从 `bc_lift_clean/.../last.pth`，Can 从 `model_epoch_50_image_v15_success_0.82.pth`，Square 从 `bc_rnn_gmm_square_clean333/.../last.pth`；三者均训练 60 epochs，学习率 3e-5，每 10 epoch 保存 checkpoint。
8. robust 后成功率：Lift clean/color/noise/occlusion 为 1.00/0.98/1.00/0.98，相比 lift-profile baseline 提升 +0.06/+0.16/+0.30/+0.42。Can 为 0.90/0.90/0.86/0.82，相比 baseline 提升 +0.08/+0.26/+0.34/+0.26。Square 为 0.74/0.76/0.70/0.56；其中 color 与 square profile baseline 0.48 比提升 +0.28，noise/occlusion 相比默认 baseline 0.62/0.48 提升 +0.08/+0.08，clean 保持 0.74。
9. 写论文时必须注明限制：当前仓库没有完整保存 CQL/IQL/BCQ 等其他算法在三任务上的结果；Lift 默认扰动没有导致下降，因此 Lift 的下降结论应基于 `baseline_profile_20260607/lift`；Square epoch 200 checkpoint 文件当前可能未保留，但训练日志和 JSON 结果引用了该模型。

请生成论文初稿时采用以下结构：

- 摘要：说明视觉模仿学习策略对视觉扰动敏感，本文基于 robomimic 对三任务进行系统评估，并提出训练期鲁棒视觉随机化以提升成功率。
- 绪论：介绍机器人模仿学习、视觉策略、环境扰动和鲁棒性的研究意义。
- 相关工作：简述行为克隆、BC-RNN-GMM、robomimic、视觉数据增强/域随机化、扰动鲁棒性评估。
- 方法：写清数据集、观察空间、三任务 baseline、扰动评估协议、`VisualCorruptor` 三类扰动、`RobustVisionRandomizer` 的训练期增强机制、微调策略。
- 实验设置：列出任务、模型配置、训练超参数、rollout 次数、horizon、扰动参数 profile。
- 实验结果：用表格给出 clean、baseline 扰动、robust 后结果，计算下降和提升，重点讨论 Lift/Can/Square 的差异。
- 讨论：分析 occlusion 通常更破坏空间线索，noise/color 对不同任务影响不同，robust randomizer 为什么能提高泛化；说明 clean 性能没有明显牺牲。
- 局限性：只覆盖当前仓库中保存的 BC/BC-RNN-GMM 结果；没有多随机种子统计置信区间；Square 部分 checkpoint 文件未完整保留；Lift 需要 stronger profile 才出现明显下降。
- 结论：总结视觉扰动会降低策略成功率，训练期鲁棒视觉随机化能显著恢复或提升三任务扰动成功率。

写作要求：

- 不要编造不存在的实验、图表、算法或数值。
- 所有数值必须使用上面的成功率。
- 术语要专业，语言适合毕业论文。
- 结果分析要区分 baseline default profile、task-specific profile 和 robust_eval。
- 可以把 `RobustVisionRandomizer` 称为“训练期视觉扰动随机化增强方法”或“鲁棒视觉随机化增强模块”，但不要夸大为理论算法突破。
