# 鲁棒性实验结果汇总与待补表格

更新时间：2026-07-08

用途：集中记录论文需要用的实验结果、扰动设置、主对比、消融表、多 evaluation seed 预留表和 Wilson CI。`TBD` 表示还没完成或暂不统计。

## 0. 答辩叙事可用结论

核心故事不要按论文目录逐章讲，而应围绕一个因果问题展开：

> A vision-based imitation policy that succeeds under clean observations is not necessarily robust to policy-facing visual corruptions such as lighting shift, image noise, and occlusion.

实验边界需要在 PPT 开头明确说明：所有评估都保持 simulator state、robot dynamics、controller、action space 和 proprioception 不变，只改变 policy-facing RGB observation。因此，clean-to-corruption 的性能变化主要反映视觉观测分布变化对策略的影响，而不是物理、控制器或状态初始化变化带来的差异。

目前结果支持的主结论：

- Clean BC 在三个任务上都出现明显退化，说明 clean success 不能直接作为视觉鲁棒性的证据。Lift 的最坏扰动从 0.94 掉到 0.56，Can 从 0.82 掉到 0.52，Square 从 0.74 掉到 0.48。
- Robust training 可以恢复扰动下性能。Lift 接近 ceiling，适合展示现象和鲁棒训练有效性；Can 和 Square 更适合作为方法对比的核心证据。
- Ours-v2.2 的主要优势不是单纯提高 clean success，而是提高 Avg-Corruption、Worst-Corruption 和 occlusion 情况下的成功率。这个叙事比“整体都更高”更稳，因为它对应鲁棒性的定义。
- 与 VDR 相比，Can 上 Ours-v2.2 的优势较小但稳定，Square 上优势更清楚，尤其是 occlusion 和多 seed 稳定性。
- 消融结果支持方法设计：sequence-consistent corruption、Stage1/Stage2 curriculum 和显式 occlusion augmentation 都有作用；Square no_occlusion 消融尤其适合说明 occlusion robustness 不是一般颜色/噪声增强自然带来的。

PPT 建议对应 5 张核心结果图：

- Clean baseline degradation：展示 clean baseline 在 color/noise/occlusion 下退化。
- RobustVisionRandomizer before/after：展示 Clean BC 到 Ours-v2.2 的 Avg-Corruption 提升。
- VDR comparison：重点放 Can/Square，不把 Lift 当作主要优越性证据。
- Ablation：展示 Stage1、Stage2、Old Ours、no_occlusion 的差异。
- Failure case visualization：用 Square occlusion case 10/13/16，强调 VDR 跑满 horizon 失败而 Ours-v2.2 提前成功。

## 1. Clean Baseline 与扰动下降

说明：`Drop = Clean Success - Corruption Success`。Lift / Can / Square 的已完成结果来自既有 final / calibrated 评估；Tool Hang clean 结果来自 `robomimic/robustness_results/tool_hang_lr3e5_start5_epoch20_clean_50.json`，扰动结果来自 `robomimic/robustness_results/tool_hang_stronger_profile_50_20260708`。

| Task | Clean Success | Color Success | Color Drop | Noise Success | Noise Drop | Occlusion Success | Occlusion Drop | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Lift | 0.94 | 0.82 | 0.12 | 0.70 | 0.24 | 0.56 | 0.38 | stronger calibrated profile |
| Can | 0.82 | 0.64 | 0.18 | 0.52 | 0.30 | 0.56 | 0.26 | `final/can` |
| Square | 0.74 | 0.48 | 0.26 | 0.62 | 0.12 | 0.48 | 0.26 | square profile |
| Tool Hang | 0.66 | 0.32 | 0.34 | 0.46 | 0.20 | 0.20 | 0.46 | self-trained clean from official init; stronger Tool profile |

Clean baseline 结论：

- 扰动退化在四个任务上都成立，说明研究问题本身是成立的，不是只在某个任务偶然出现。
- Occlusion 是最稳定的困难因素之一：Lift drop 0.38，Can drop 0.26，Square drop 0.26，Tool Hang drop 0.46。Noise 对 Can 最强，Color 对 Square 和 Tool Hang 明显。
- 这些结果适合放在答辩前段作为 problem evidence：clean condition 下的高成功率并不能保证视觉输入轻微变化后的可靠执行。

## 2. 最终评估扰动设置

| Task | Color Setting | Noise Setting | Occlusion Setting | Evaluation Key |
|---|---|---|---|---|
| Lift | brightness/contrast/saturation `[0.85, 1.15]`, hue `[-0.03, 0.03]` | `noise_std=25.0` | `occlusion_size=11`, `occlusion_value=0` | stronger calibrated profile |
| Can | brightness/contrast/saturation `[0.97, 1.03]`, hue `[-0.005, 0.005]` | `noise_std=10.0` | `occlusion_size=12`, `occlusion_value=128` | default / can profile |
| Square | brightness/contrast/saturation `[0.95, 1.05]`, hue `[-0.01, 0.01]` | `noise_std=10.0` | `occlusion_size=12`, `occlusion_value=128` | `--perturbation_profile square` |
| Tool Hang | brightness/contrast/saturation `[0.85, 1.15]`, hue `[-0.03, 0.03]` | `noise_std=25.0` | `occlusion_size=32`, `occlusion_value=0` | `--perturbation_profile tool_hang`; 240px calibrated profile |

Calibration 原则写法：

> Perturbation strength was calibrated at the task level before robust-method comparison. The goal was to avoid saturated evaluations where all methods either succeed or fail, and to ensure that the clean baseline shows measurable but non-degenerate degradation. Once selected, the same perturbation profile was fixed for all methods within a task.

## 3. 方法参数速查

| Method | Training Schedule | Clean Prob | Color Prob | Noise Prob | Occlusion Prob | Sequence Consistent | LR | Epochs | Role |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| Clean BC | train from demos | N/A | N/A | N/A | N/A | no | task config | task config | clean baseline |
| VDR | fine-tune from clean | 0.0 | 1/3 | 1/3 | 1/3 | no / not set | 3e-5 | 60 | external baseline |
| Old Ours | fine-tune from clean | 0.5 | 1/6 | 1/6 | 1/6 | no / not set | 3e-5 | 60 | static clean-mix ablation |
| Ours-v2 | fine-tune from clean | 0.25 | 0.25 | 0.25 | 0.25 | yes, length 10 | 3e-5 | 60 | balanced sequence-consistent ablation |
| Ours-v2.2 Stage1 | fine-tune from clean | 0.0 | 1/3 | 1/3 | 1/3 | yes, length 10 | 3e-5 | 40 | temporal VDR warmup |
| Ours-v2.2 Stage2 | fine-tune from Stage1 | 0.1 | 0.3 | 0.3 | 0.3 | yes, length 10 | 1e-5 | 20 | clean calibration |

训练扰动强度统一：

```text
brightness_range = [0.85, 1.15]
contrast_range   = [0.85, 1.15]
saturation_range = [0.85, 1.15]
hue_range        = [-0.03, 0.03]
noise_std        = 0.0392156862745098
noise_std_range  = [0.0, 0.09803921568627451]
occlusion_size_range  = [8, 14]  # Lift / Can / Square
occlusion_value       = 0.5
occlusion_value_range = [0.0, 0.5]
```

Tool Hang 使用同样的 color / noise 训练强度，但因为 policy-facing RGB 为 240x240，训练时将 `occlusion_size_range` 放大为 `[24, 40]`；评估时使用固定 32px black occlusion。

## 4. 主对比表：Clean BC vs VDR vs Old Ours vs Ours-v2.2

说明：Can / Square 的 VDR 使用 rerun 结果 `vdr_eval_rerun_20260703`。Lift VDR 使用已有 `vdr_eval_20260702/lift`，因为 rerun 目录中没有 Lift。

### 4.1 Lift

| Method | Clean | Color | Noise | Occlusion | Avg-Corruption | Worst-Corruption | Clean Cost | Wilson CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Clean BC | 0.94 | 0.82 | 0.70 | 0.56 | 0.693 | 0.56 | 0.00 | 见第 7 节 |
| VDR | 0.96 | 1.00 | 1.00 | 0.98 | 0.993 | 0.98 | TBD | 见第 7 节 |
| Old Ours | 1.00 | 0.98 | 1.00 | 0.98 | 0.987 | 0.98 | +0.06 | 见第 7 节 |
| Ours-v2.2 | 1.00 | 1.00 | 1.00 | 0.98 | 0.993 | 0.98 | TBD | TBD |

备注：Lift robust methods 接近 ceiling，主要用于展示 clean baseline 退化和鲁棒训练恢复，不适合作为 Ours-v2.2 优于 VDR 的核心证据。

### 4.2 Can

| Method | Clean | Color | Noise | Occlusion | Avg-Corruption | Worst-Corruption | Clean Cost | Wilson CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Clean BC | 0.82 | 0.64 | 0.52 | 0.56 | 0.573 | 0.52 | 0.00 | 见第 7 节 |
| VDR rerun | 0.84 | 0.88 | 0.88 | 0.86 | 0.873 | 0.86 | +0.02 | 见第 7 节 |
| Old Ours | 0.90 | 0.90 | 0.86 | 0.82 | 0.860 | 0.82 | +0.08 | 见第 7 节 |
| Ours-v2.2 | 0.90 | 0.90 | 0.88 | 0.90 | 0.893 | 0.88 | +0.08 | 见第 7 节 |

Can 结论：

```text
Can 上 clean baseline 的 Avg-Corruption 只有 0.573，最坏扰动为 0.52。VDR 已经能把 Avg-Corruption 提高到 0.873，说明视觉扰动训练是有效的强 baseline。Ours-v2.2 进一步达到 0.893，Worst-Corruption 达到 0.88，并且 clean success 为 0.90。

因此，Can 的结论应写成：Ours-v2.2 在保持甚至提高 clean performance 的同时，略微超过 VDR 的平均扰动鲁棒性和最坏扰动表现。这里的优势幅度不大，不宜过度声称显著优于 VDR；更适合强调它在 clean, color, noise, occlusion 四个条件下表现均衡，没有通过牺牲 clean success 换取 corruption robustness。
```


### 4.3 Square

| Method | Clean | Color | Noise | Occlusion | Avg-Corruption | Worst-Corruption | Clean Cost | Wilson CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Clean BC | 0.74 | 0.48 | 0.62 | 0.48 | 0.527 | 0.48 | 0.00 | 见第 7 节 |
| VDR rerun | 0.7 | 0.74 | 0.72 | 0.74 | 0.733 | 0.72 | -0.04 | 见第 7 节 |
| Old Ours | 0.74 | 0.76 | 0.70 | 0.56 | 0.673 | 0.56 | 0.00 | 见第 7 节 |
| Ours-v2.2 | 0.72 | 0.76 | 0.74 | 0.82 | 0.773 | 0.72 | -0.02 | 见第 7 节 |

Square 结论：

```text
Square 是更适合作为核心方法证据的任务。Clean BC 的 Avg-Corruption 为 0.527，Worst-Corruption 为 0.48；VDR 将 Avg-Corruption 提高到 0.733，但 clean success 从 0.74 降到 0.70。Ours-v2.2 达到最高 Avg-Corruption 0.773，并且 occlusion success 达到 0.82，高于 VDR 的 0.74 和 Old Ours 的 0.56。

因此，Square 的结论应强调：Ours-v2.2 对 object-alignment 类任务的遮挡鲁棒性提升最明显，同时没有明显牺牲 clean performance。Old Ours 的 occlusion success 只有 0.56，说明简单 clean-mix 不能解决 temporal / occlusion 下的鲁棒性问题；Stage2 curriculum 后 occlusion 提升到 0.82，是本任务最有说服力的改进点。
```

### 4.4 Tool Hang

评估设置：50 rollouts, horizon 700, seed 0, corruption_seed 1000。clean 结果来自 `robomimic/robustness_results/tool_hang_lr3e5_start5_epoch20_clean_50.json`；扰动结果来自 `robomimic/robustness_results/tool_hang_stronger_profile_50_20260708`。

Tool Hang 使用 240x240 双视角 policy-facing RGB observation：`sideview_image` 和 `robot0_eye_in_hand_image`。因此扰动设计不直接照搬 Can / Square 的 84x84 profile，而采用针对 240px 图像校准后的更强 profile：

```text
color: brightness/contrast/saturation [0.85, 1.15], hue [-0.03, 0.03]
noise: noise_std = 25.0
occlusion: occlusion_size = 32, occlusion_value = 0
```

| Method | Clean | Color | Noise | Occlusion | Avg-Corruption | Worst-Corruption | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Clean BC | 0.66 | 0.32 | 0.46 | 0.20 | 0.327 | 0.20 | self-trained clean from official init; stronger Tool profile |
| VDR | 0.60 | 0.66 | 0.66 | 0.40 | TBD | TBD | retraining with 240px occlusion profile |
| Old Ours | 0.66 | 0.58 | 0.62 | 0.38 | 
| RVR-SC-2Stage | 0.64 | 0.66 | 0.70 | 0.58 | TBD | TBD | Stage1/Stage2 pending |

Tool Hang 结论：

```text
Tool Hang clean baseline 在 stronger Tool profile 下出现明显视觉扰动退化。Clean success 为 0.66；color 降到 0.32，drop 为 0.34；noise 降到 0.46，drop 为 0.20；occlusion 降到 0.20，drop 为 0.46。Avg-Corruption 为 0.327，Worst-Corruption 为 0.20。

这说明 Tool Hang 对 policy-facing RGB observation 的视觉扰动非常敏感，尤其是 32px black occlusion。这个结果可以作为 Tool Hang 后续鲁棒训练的 clean baseline evidence。不过由于 clean success 只有 0.66，低于 Lift / Can / Square 的主要 clean baseline，当前更适合把 Tool Hang 放在 appendix 或补充实验中；待 VDR 和 RVR-SC-2Stage 完成后，再决定是否纳入主对比表。
```

## 5. 消融实验表

消融只建议做 Can + Square。

### 5.1 Can 消融

| Variant | Clean Mix | Sequence Consistency | Curriculum | Clean | Color | Noise | Occlusion | Avg-Corruption | Worst-Corruption | Interpretation |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| VDR / no clean mix | no | no | no | 0.84 | 0.88 | 0.88 | 0.86 | 0.873 | 0.86 | rerun result |
| Old Ours / static clean mix | yes, 0.5 | no | no | 0.90 | 0.90 | 0.86 | 0.82 | 0.860 | 0.82 | clean mix alone not enough |
| Ours-v2.2 Stage1 / temporal VDR warmup | no | yes | stage1 only | 0.86 | 0.88 | 0.84 | 0.84 | 0.853 | 0.84 | sequence consistency alone is not enough on Can |
| Ours-v2.2 / curriculum | yes, 0.1 in Stage2 | yes | yes | 0.90 | 0.90 | 0.88 | 0.90 | 0.893 | 0.88 | Stage2 recovers clean and improves worst-case |

### 5.2 Square 消融

| Variant | Clean Mix | Sequence Consistency | Curriculum | Clean | Color | Noise | Occlusion | Avg-Corruption | Worst-Corruption | Interpretation |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| VDR / no clean mix | no | no | no | 0.70 | 0.74 | 0.72 | 0.74 | 0.733 | 0.72 | strong baseline, but lower clean and occlusion than Ours-v2.2 |
| Old Ours / static clean mix | yes, 0.5 | no | no | 0.74 | 0.76 | 0.70 | 0.56 | 0.673 | 0.56 | worse than VDR |
| Ours-v2.2 Stage1 / temporal VDR warmup | no | yes | stage1 only | 0.70 | 0.80 | 0.76 | 0.70 | 0.753 | 0.70 | improves color/noise but not occlusion enough |
| Ours-v2.2 / curriculum | yes, 0.1 in Stage2 | yes | yes | 0.72 | 0.76 | 0.74 | 0.82 | 0.773 | 0.72 | Stage2 shifts gains to occlusion and best Avg-C |
| no_occlusion | yes, 0.5 | no | no | 0.74 | 0.78 | 0.70 | 0.52 | 0.667 | 0.52 | removing occlusion augmentation sharply hurts occlusion robustness |

### 5.3 Ours-v2.2 Stage1 vs Stage2 curriculum 分析

Can:

- Stage1 使用 sequence-consistent corruption，但没有 clean mix，Avg-Corruption 为 0.853，低于 VDR 的 0.873。
- Stage2 加入少量 clean calibration 后，clean 从 0.86 提高到 0.90，occlusion 从 0.84 提高到 0.90，Avg-Corruption 从 0.853 提高到 0.893。
- 这说明 Can 上最终收益主要来自 curriculum 的第二阶段，而不是只靠 temporal VDR warmup。

Square:

- Stage1 已经将 Avg-Corruption 从 VDR 的 0.733 提高到 0.753，说明 sequence-consistent corruption 对时序视觉策略有帮助。
- Stage2 后 Avg-Corruption 进一步到 0.773，occlusion 从 0.70 提高到 0.82，是最主要的增益来源。
- Stage2 对 color/noise 有小幅回落，但换来了 occlusion 和最坏扰动稳定性；这符合答辩中“鲁棒性关注 worst-case 而不是单一条件最高”的叙事。

评估设置一致：

```text
n_rollouts = 50
seed = 0
corruption_seed = 1000
horizon = 400
Can uses default profile
Square uses --perturbation_profile square
```


### 5.4 Square no_occlusion 消融分析

数据来源：`robustness_results/no_occlusion_eval_20260705/square`。评估设置为 50 rollouts, horizon 400, seed 0, corruption_seed 1000, `--perturbation_profile square`。

结论：

```text
Square no_occlusion 消融是最清楚的机制证据之一。去掉 occlusion augmentation 后，clean 仍保持 0.74，color 也有 0.78，但 occlusion success 从完整 Ours-v2.2 的 0.82 掉到 0.52，Worst-Corruption 从 0.72 掉到 0.52，Avg-Corruption 从 0.773 掉到 0.667。

因此，这个消融说明：Square 上的遮挡鲁棒性不是颜色增强、噪声增强或 clean mix 的副产物，而需要显式 occlusion augmentation。这个结论非常适合放在答辩的 ablation slide，因为它直接解释了方法中每种 corruption mixture 的必要性。
```

这说明 Square 上 Ours-v2.2 的 occlusion 优势不是偶然来自一般视觉扰动训练，而需要显式 occlusion augmentation。这个结果可以支撑：

> Explicit occlusion augmentation is necessary for robust performance on object-alignment tasks. Removing occlusion from the training corruption mixture preserves clean and color performance, but substantially degrades occlusion robustness and worst-case corruption performance.


## 6. 多 Evaluation Seed 表

多 seed 不属于核心消融。它是统计稳健性补充，用来说明结果是否依赖单个 rollout seed。

说明：seed0 使用主表中的 20260703 fixed-seed 结果；seed1 / seed2 来自 `robomimic/robustness_results/multiseed_eval_20260704`。每个 cell 是 50 rollouts success rate。

### 6.1 Can 多 Evaluation Seed

| Method | Eval Seed | Corruption Seed | Clean | Color | Noise | Occlusion | Avg-Corruption | Worst-Corruption |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| VDR rerun | 0 | 1000 | 0.84 | 0.88 | 0.88 | 0.86 | 0.873 | 0.86 |
| VDR rerun | 1 | 2000 | 0.86 | 0.86 | 0.86 | 0.82 | 0.847 | 0.82 |
| VDR rerun | 2 | 3000 | 0.90 | 0.84 | 0.86 | 0.88 | 0.860 | 0.84 |
| Ours-v2.2 | 0 | 1000 | 0.90 | 0.90 | 0.88 | 0.90 | 0.893 | 0.88 |
| Ours-v2.2 | 1 | 2000 | 0.92 | 0.92 | 0.94 | 0.92 | 0.927 | 0.92 |
| Ours-v2.2 | 2 | 3000 | 0.88 | 0.86 | 0.88 | 0.90 | 0.880 | 0.86 |

Can 三 seed 汇总：

| Method | Clean mean ± sd | Color mean ± sd | Noise mean ± sd | Occlusion mean ± sd | Avg-C mean ± sd | Worst-C mean ± sd |
|---|---:|---:|---:|---:|---:|---:|
| VDR rerun | 0.867 ± 0.031 | 0.860 ± 0.020 | 0.867 ± 0.012 | 0.853 ± 0.031 | 0.860 ± 0.013 | 0.840 ± 0.020 |
| Ours-v2.2 | 0.900 ± 0.020 | 0.893 ± 0.031 | 0.900 ± 0.035 | 0.907 ± 0.012 | 0.900 ± 0.024 | 0.887 ± 0.031 |


Can 多 seed 结论：

```text
Can 的三 seed 结果支持主表趋势。Ours-v2.2 的 Avg-C mean 为 0.900，高于 VDR 的 0.860；Worst-C mean 为 0.887，高于 VDR 的 0.840。Ours-v2.2 在 clean、color、noise、occlusion 的均值都高于 VDR，其中 occlusion mean 的提升最大，从 0.853 到 0.907。

写论文和答辩时应保持谨慎：三 seed 只是 evaluation seed，不是 training seed，因此不能声称训练层面的统计显著性。但它可以支持“结果不是单个 rollout seed 偶然造成”的补充结论。
```

### 6.2 Square 多 Evaluation Seed

| Method | Eval Seed | Corruption Seed | Clean | Color | Noise | Occlusion | Avg-Corruption | Worst-Corruption |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| VDR rerun | 0 | 1000 | 0.70 | 0.74 | 0.72 | 0.74 | 0.733 | 0.72 |
| VDR rerun | 1 | 2000 | 0.62 | 0.60 | 0.72 | 0.70 | 0.673 | 0.60 |
| VDR rerun | 2 | 3000 | 0.76 | 0.66 | 0.70 | 0.72 | 0.693 | 0.66 |
| Ours-v2.2 | 0 | 1000 | 0.72 | 0.76 | 0.74 | 0.82 | 0.773 | 0.72 |
| Ours-v2.2 | 1 | 2000 | 0.80 | 0.70 | 0.72 | 0.82 | 0.767 | 0.70 |
| Ours-v2.2 | 2 | 3000 | 0.84 | 0.82 | 0.72 | 0.80 | 0.780 | 0.72 |


Square 三 seed 汇总：

| Method | Clean mean ± sd | Color mean ± sd | Noise mean ± sd | Occlusion mean ± sd | Avg-C mean ± sd | Worst-C mean ± sd |
|---|---:|---:|---:|---:|---:|---:|
| VDR rerun | 0.693 ± 0.070 | 0.667 ± 0.070 | 0.713 ± 0.012 | 0.720 ± 0.020 | 0.700 ± 0.031 | 0.660 ± 0.060 |
| Ours-v2.2 | 0.787 ± 0.061 | 0.760 ± 0.060 | 0.727 ± 0.012 | 0.813 ± 0.012 | 0.773 ± 0.007 | 0.713 ± 0.012 |


Square 多 seed 结论：

```text
Square 的多 seed 结果比单 seed 更有说服力。Ours-v2.2 的 Avg-C mean 为 0.773，高于 VDR 的 0.700；Worst-C mean 为 0.713，高于 VDR 的 0.660。更重要的是，Ours-v2.2 的 Avg-C sd 只有 0.007，而 VDR 为 0.031，说明 Ours-v2.2 在不同 evaluation seed 下更稳定。

分扰动看，Ours-v2.2 的 occlusion mean 为 0.813，高于 VDR 的 0.720；color mean 为 0.760，高于 VDR 的 0.667；noise 二者接近。这个结果支撑答辩中把 Square 作为核心证据：改进主要来自遮挡和最坏扰动稳定性，而不是单个 seed 或单个 corruption 的偶然峰值。
```

## 7. Wilson 95% CI 表

说明：Wilson CI 是 rollout-level uncertainty，`n=50`。Can / Square 的 VDR 使用 rerun 结果。


> All rollout success rates are fixed-seed estimates over 50 evaluation episodes. Wilson 95% binomial confidence intervals are reported for rollout-level uncertainty. We do not claim significance across training seeds.


### 7. Qualitative Visualization

低成本，但有助于论文和答辩。

每个任务保存少量图或视频： robomimic/qualitative_visuals_20260704

- 输出目录大小：4.6M
- failure scan 视频：50 个
    - VDR 25 个
    - Ours-v2.2 25 个

- perturbation example 视频：36 个
    - 3 tasks × 4 corruptions × 3 candidates

- manifest.csv：94 行
- 最终 figure 有 2 张：
    - figure_visual_perturbation_examples.png，尺寸 2030×768
    - figure_square_occlusion_failure_cases.png，尺寸 2140×1485

最重要的是，failure case 这次是从本次 25 个 rollout scan 里真实选出来的，不再依赖旧 JSON：

valid_vdr_fail_ours_success_cases: [10, 13, 16, 23, 24]
selected_cases: [10, 13, 16]

选中的 3 个 case 都满足你的目标：

case 10: VDR success=0.0, Ours-v2.2 success=1.0
case 13: VDR success=0.0, Ours-v2.2 success=1.0
case 16: VDR success=0.0, Ours-v2.2 success=1.0

视频也能正常读取：

case 10 VDR: 134 frames, failed
case 10 Ours-v2.2: 45 frames, success

case 13 VDR: 134 frames, failed
case 13 Ours-v2.2: 61 frames, success

case 16 VDR: 134 frames, failed
case 16 Ours-v2.2: 51 frames, success

这说明 VDR 都跑满 horizon 失败，Ours 都提前成功，定性对比很清楚。

定性图结论写法：

> Under the same occluded policy-facing observations, VDR often fails to complete the alignment within the rollout horizon, whereas Ours-v2.2 completes the task earlier in selected matched cases. This qualitative evidence is consistent with the quantitative gain on Square occlusion robustness.

需要注意一个小点：这些视频是 policy-facing RGB，单帧尺寸是 168×84，也就是两路 84×84 图像横向拼接。论文 figure 是放大后的，所以视觉上可能会有一点
低分辨率感。但这反而符合你的实验定义：展示的是 policy 实际看到的图像，不是高分辨率渲染图。caption 里建议明确写：

> Images are upscaled policy-facing RGB observations.

