# 实验研发 Roadmap（压缩全量筛选 → 论文全量定稿）

本路线用于在不牺牲论文实验严谨性的前提下，显著压缩日常研发与消融周期。

- **日常研发与消融主线**：优先使用 **L0–L2 快速筛查** + **L3 压缩版全量方案（`--full-10plus3`）** 验证思路与相对收益。
- **论文正文与正式成绩口径**：论文实验设置与最终报告指标**保持最初的全量正式实验设置不变**（见下文 L4，以及 [协议说明](owod-benchmarks.md)）。
- **严格隔离原则**：L0–L3 产出的权重仅作内部筛选与方向判断依据，**禁止**用于初始化 L4 正式链，也**禁止**将 L0–L3 的指标直接作为论文正式结果报告。

---

## 分级漏斗流程（L0 → L4）

| 阶段 | 目的 | 数据范围 | 训练预算 | 典型耗时 | 晋级下一级条件 |
| --- | --- | --- | --- | --- | --- |
| **L0 离线验证** | 验证打分、排序、阈值、后处理逻辑 | 已有 checkpoint 的推理特征/预测 | 0 训练（仅推理/拟合） | 分钟级 | 离线指标或分布有明确正向收益 |
| **L1 机制验证** | 验证新 loss、梯度流、路由/结构无异常 | 官方训练集（按步截断） | 按 iteration 截断（如 150–900 steps） | 10–30 分钟 | 数值稳定、梯度与方向符合预期 |
| **L2 子集/单阶段快筛** | 消融、超参粗调、单任务改动筛选 | `2,000` 图训练集子集，或固定父权重跑单阶段 | 8+4 epochs / `--task1-only` | 小时级 | 同子集、同种子、同父权重下优于 baseline |
| **L3 压缩版全量（主力）** | 在完整数据分布上验证四任务闭环趋势 | **官方全量** `split_manifest.json` | **10+3 epochs**（共 49 epochs） | 显著短于 209 epochs | 完整 M/S-OWODB 闭环上稳定优于对照 |
| **L4 论文全量正式链** | 产出论文最终指标与可复现正式权重 | **官方全量** `split_manifest.json` | **最初全量正式设置**（如 50+3 共 209 epochs） | 完整长训练 | 仅针对 L3 锁定的最终候选执行 |

---

## 各阶段说明与常用入口

### L0：零训练离线 Probe / Replay
- **适用改动**：未知打分公式、已知/未知排序权重、重复框抑制、后处理阈值。
- **做法**：基于已有 checkpoint 的缓存特征或预测结果运行 `tools/owod/diagnostics/probe_*.py`、`tools/owod/diagnostics/replay_*.py`，不重新训练 DETR。

### L1：极短步数机制验证
- **适用改动**：新的损失项、GNN/Adapter 结构、路由机制、优化器/学习率策略。
- **入口**：`tools/owod/local_transition_check.py`（使用 `--steps`、`--task2-steps`、`--finetune-steps` 控制预算）。
- **注意**：仅看机制是否生效与数值稳定性，不用于对比最终 AP。

### L2：小数据抽样与固定父权重快筛
- **方式 A（小数据子集）**：使用 `tools/owod/screening_data.py`（默认 `2,000` 训练图 + `400` 验证图，不接触官方测试集），配合 `tools/owod/run_benchmark.py --owod-screening <screening.json>`（默认 `--screen-increment-epochs 8 --screen-finetune-epochs 4`）。
- **方式 B（固定父权重 / 单阶段）**：
  - 仅改 Task 1 未知发现：加 `--task1-only`。
  - 仅改 Task 2+ 增量或防遗忘：固定同一个已训好的 Task 1/Task 2 父权重（如 `--screen-shared-task1` 或固定 parent checkpoint 脚本），只对比后续阶段，避免重复训练前置任务。

### L3：压缩版全量实验方案（日常全量闭环主力）
在完整官方数据上以压缩 epoch 跑通四任务七阶段（`Task 1 increment` → `Task 2–4 increment + finetune`），兼顾数据分布真实性与迭代速度：

- **数据与协议**：官方全量 `data/owod/{m-owodb,s-owodb}/split_manifest.json`（不抽样、不改评测口径）。
- **预算与配置**：每任务 **10 epochs** `increment` + Task 2–4 各 **3 epochs** `finetune`（合计 **49 epochs**）；DINO ResNet-50 预训练、`--recipe ow-detr-paper --seed 42 --nproc-per-node 2 --batch-size 1 --activation-checkpointing`。
- **参考命令（以 M/S-OWODB 为例）**：

```bash
python tools/owod/run_benchmark.py \
  --full-10plus3 \
  --method discovery \
  --instance-mode matched \
  --discovery-scoring focal \
  --recipe ow-detr-paper \
  --manifest data/owod/s-owodb/split_manifest.json \
  --backbone-weights pretrained/dino_resnet50.pth \
  --output-dir exps/owod/full-10plus3-candidate \
  --gpus 0,1 --nproc-per-node 2 --batch-size 1 \
  --num-workers 4 --seed 42 --activation-checkpointing
```

- **对照组**：同配置将 `--method discovery` 替换为 `--method control`（或对比已有基准）。

### L4：论文最初全量正式实验设置（最终定稿口径）
论文中描述的实验设置与最终表格成绩**仍以最初的全量正式设置为准**，仅对 L3 阶段锁定的候选方案启动：

- **正式设置**：`--g1-5`（`50` epochs `increment`、`lr=5e-5`；Task 2–4 各 `3` epochs `finetune`、`lr=1.5e-5`，4 任务共 **209 epochs**；双卡 RTX 3090，`--nproc-per-node 2 --batch-size 1`，DINO ResNet-50，`--recipe ow-detr-paper --seed 42 --activation-checkpointing`），或按论文对应对照的 `ow-detr-paper` 全量设置（50+20 epochs）。
- **启动入口**：见 [OWOD 入口说明](../tools/owod/README.md) 与 `tools/owod/run_g1_5_formal.sh`。
- **评测与报告**：M-OWODB（VOC 积分 AP50）与 S-OWODB（VOC07 11 点 AP50）分别独立报告，Task 1–3 报告 Previous / Current / Known AP50 及 U-Recall / WI@recall=0.8 / A-OSE（Task 4 仅报 Known 类 AP50）。
