# 定性失败案例可视化说明

本目录保存鲁棒性实验的定性可视化结果。当前失败案例重点展示 **occlusion 扰动**，因为遮挡最容易从 policy-facing RGB observation 中直观看到策略失败与恢复的差异。

这些图和视频用于论文与答辩 PPT：

- 论文中优先使用 `figures/` 下的 PNG 或 PDF 静态图。
- 答辩 PPT 中优先使用 GIF 或 MP4 动图。
- 每个 matched case 使用相同 rollout index 和相同扰动设置，对比 VDR 与 Ours-v2.2 的行为差异。
- 实验因果边界保持不变：simulator state、robot dynamics、controller、proprioception 都不变，只改变 policy-facing RGB observation。

## 推荐使用的主图

### Square + Tool Hang 合并图

如果要在 PPT 或论文中把 Square 和 Tool Hang 一起呈现，优先使用这张合并图：

- `figures/figure_square_tool_occlusion_failure_cases_publication.png`
- `figures/figure_square_tool_occlusion_failure_cases_publication.pdf`

这张图展示两个任务在 occlusion 扰动下的 matched rollout 终态帧。每个任务都选取了 VDR 失败、Ours-v2.2 成功的案例，用来说明鲁棒性增强并不是只在单一任务上成立。

### Square 详细时序图

如果需要解释 Square 中失败过程的时间演化，使用：

- `figures/figure_square_occlusion_failure_cases_publication.png`
- `figures/figure_square_occlusion_failure_cases_publication.pdf`

Square 选取案例：

| Case | VDR | Ours-v2.2 | 说明 |
|---:|---|---|---|
| 010 | failed | success | VDR 在遮挡下未能恢复，Ours 完成任务。 |
| 013 | failed | success | 相同视觉扰动下，Ours 表现出更好的鲁棒性。 |
| 016 | failed | success | 独立 matched rollout，支持同一结论。 |

### Tool Hang 详细时序图

如果需要说明 Tool Hang 中也存在类似的鲁棒性差异，使用：

- `figures/figure_tool_hang_occlusion_failure_cases_publication.png`
- `figures/figure_tool_hang_occlusion_failure_cases_publication.pdf`

Tool Hang 选取案例：

| Case | VDR epoch20 | Ours-v2.2 Stage2 | 说明 |
|---:|---|---|---|
| 003 | failed | success | VDR 在遮挡下失败，Ours 完成任务。 |
| 010 | failed | success | 相同 rollout index 和扰动设置下，两个策略结果不同；动图使用完整 rollout 时间归一化采样，避免只展示早期阶段。 |
| 024 | failed | success | 独立案例，进一步支持 Tool Hang 的鲁棒性提升。 |

Tool Hang failure scan 共找到 4 个按 success 指标有效的 VDR-fail / Ours-success 案例：`003`、`010`、`016`、`024`。其中 `016` 的终态视频在视觉上容易被误解为两边都成功，因此不作为论文/PPT 推荐案例；主图和动图使用 `003`、`010`、`024`。

## 答辩 PPT 动图

GIF 适合直接插入 PPT。若 GIF 播放不稳定，可以使用对应 MP4。

Square GIF：

- `gifs/failure_cases/square_occlusion/square_occlusion_case010_vdr_failed_ours_success.gif`
- `gifs/failure_cases/square_occlusion/square_occlusion_case013_vdr_failed_ours_success.gif`
- `gifs/failure_cases/square_occlusion/square_occlusion_case016_vdr_failed_ours_success.gif`

Tool Hang GIF：

- `gifs/failure_cases/tool_hang_occlusion/tool_hang_occlusion_case003_vdr_failed_ours_success.gif`
- `gifs/failure_cases/tool_hang_occlusion/tool_hang_occlusion_case010_vdr_failed_ours_success.gif`
- `gifs/failure_cases/tool_hang_occlusion/tool_hang_occlusion_case024_vdr_failed_ours_success.gif`

Square MP4：

- `side_by_side_videos/failure_cases/square_occlusion/square_occlusion_case010_vdr_failed_ours_success.mp4`
- `side_by_side_videos/failure_cases/square_occlusion/square_occlusion_case013_vdr_failed_ours_success.mp4`
- `side_by_side_videos/failure_cases/square_occlusion/square_occlusion_case016_vdr_failed_ours_success.mp4`

Tool Hang MP4：

- `side_by_side_videos/failure_cases/tool_hang_occlusion/tool_hang_occlusion_case003_vdr_failed_ours_success.mp4`
- `side_by_side_videos/failure_cases/tool_hang_occlusion/tool_hang_occlusion_case010_vdr_failed_ours_success.mp4`
- `side_by_side_videos/failure_cases/tool_hang_occlusion/tool_hang_occlusion_case024_vdr_failed_ours_success.mp4`

## 原始证据文件

Square 选取案例记录：

- `selected_failure_cases.json`

Tool Hang 选取案例记录：

- `selected_failure_cases_tool_hang.json`

Tool Hang failure scan 记录：

- `tool_hang_failure_scan_manifest/manifest.csv`
- `tool_hang_failure_scan_manifest/manifest.json`

原始 matched rollout 视频：

- `raw_videos/failure_scan/square_occlusion/vdr/`
- `raw_videos/failure_scan/square_occlusion/ours_v22/`
- `raw_videos/failure_scan/tool_hang_occlusion/vdr_epoch20/`
- `raw_videos/failure_scan/tool_hang_occlusion/ours_v22_stage2/`

静态图使用的抽帧：

- `frames/failure_cases/square_occlusion/`
- `frames/failure_cases/tool_hang_occlusion/`

## 论文与答辩中的建议表述

这些失败案例可视化不是为了替代定量成功率表，而是作为定量结果的定性补充。它们展示了在相同 rollout seed 和相同 occlusion 扰动下，VDR 可能失败，而 Ours-v2.2 可以完成任务。

由于实验只改变 policy-facing RGB observation，simulator state、robot dynamics、controller 和 proprioception 均保持不变，因此这些案例可以支持论文中的 causal interpretation：性能差异主要来自视觉鲁棒性，而不是环境状态、控制器或机器人动力学的变化。

答辩 PPT 中建议先放 `figure_square_tool_occlusion_failure_cases_publication.png` 作为总览，然后各选一个 Square GIF 和一个 Tool Hang GIF 展示动态过程。这样既能覆盖两个任务，又不会让 failure case 页面过载。
