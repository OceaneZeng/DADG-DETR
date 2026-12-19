# 实验研发 Roadmap

## 第一阶段里程碑

同一锁定候选须在 M-OWODB 和 S-OWODB 分别完成 50+20 正式链（四任务七阶段）。取 Task 1 增量末轮和 Task 2–4 均衡微调末轮的作者测试集结果。两套协议分别按任务、按列排名，**所有适用列均须第一或第二**。名次为 1 加上该列成绩严格更高的外部方法数，同分并列。缺失的正式端点待核验，不跨任务或跨协议取平均。

按 2026-12-19 核对的论文稿 `experiments.tex` 的 `tab:main_mowodb` 和 `tab:main_sowodb`，外部对照为 ORE-EBUI（去除 EBUI）、OW-DETR、CAT、PROB、OrthogonalDet 和 DEUS。各方法每列只计一次。M 表的 PROB† 和 OrthogonalDet† 采用 Heo 等表 1 修正重复标注后的复现行，需标明与原表的差异。其他指定论文继续按原表另报，内部对照、消融、训练源面板和草稿占位值不参加排名。

综合指标 H-Score 为 Known AP50 与 U-Recall 的调和平均。主要指标为 Previous、Current、Known AP50 和 U-Recall。Task 1 无 Previous，Current 与 Known 只计一列。Task 4 无 U-Recall 和 H-Score。WI@0.8、A-OSE、未知预测数与精度另报。

**DEUS 在每个适用列都计入排名。** Task 2–4 的 Previous、Current、Known AP50 除须排前二外，还须逐项严格高于 DEUS，持平也不达标。Task 1 的 AP50 只要求前二。Task 1–3 的 U-Recall 和 H-Score 允许低于 DEUS，仍须报告 DEUS 的数值及本方法的全表名次。只低于 DEUS 时排第二，若还低于另一种方法则未达标。

下表为两张主表的验收线（%）。每列先取六个外部方法的第二高分，再对 Task 2–4 的 AP50 同时应用 DEUS 的严格下限。以未四舍五入的候选成绩比较。若对照表修订，须按同一规则重新核对。

| 协议 | Task | Previous AP50 | Current AP50 | Known AP50 | U-Recall | H-Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M | 1 | — | ≥ 66.2 | 同 Current | ≥ 36.3 | ≥ 46.6 |
| M | 2 | > 61.0 | > 45.7 | > 53.3 | ≥ 30.2 | ≥ 38.0 |
| M | 3 | > 53.4 | > 43.3 | > 50.1 | ≥ 29.3 | ≥ 35.7 |
| M | 4 | > 50.5 | > 32.8 | > 46.0 | — | — |
| S | 1 | — | ≥ 73.4 | 同 Current | ≥ 24.6 | ≥ 36.6 |
| S | 2 | ≥ 66.3 | > 43.0 | > 52.7 | ≥ 27.9 | ≥ 36.1 |
| S | 3 | > 53.6 | > 45.4 | > 50.9 | ≥ 31.9 | ≥ 38.6 |
| S | 4 | > 50.7 | > 42.8 | > 48.8 | — | — |

例如，S Task 2 的 Previous AP50 即使超过 DEUS 的 63.5%，仍须达到 66.3% 才能进入前二。M Task 2 的同一列若与 DEUS 同为 61.0%，即使并列第二也未通过。

第一阶段达标后继续核对全部指定论文的适用项目，最终目标仍为双协议正式端点逐项超越。50+20 正式链的 Task 1、Task 2 提前停止条件只控制该配方是否继续训练，不能替代这里的完整链验收。

## 选择训练日程

**G1-6-11 日常实验用 10+3，论文正式训练用 50+20。** 两套日程使用相同的方法和数据范围。10+3 完成四个任务后，与同协议、同预算的本地 Deformable DETR 对照比较。50+20 从 DINO 权重独立初始化，保留原有严格门槛。完整跑完 10+3 每套协议每种方法需要 49 轮，比 50+20 少 211 轮（81.2%）。实际用时还包括校准、评估和保存权重。

M-OWODB 和 S-OWODB 独立训练、独立报告。Task 1 只做增量训练，Task 2–4 各自先增量再用作者均衡记忆清单微调。下表按单协议完整七阶段计算，检测器总轮数为 `4 × 增量轮数 + 3 × 微调轮数`，不计三次 GNN 校准。

| 用途 | `run_benchmark.py` 选项 | 每次增量 | 每次微调 | 总轮数 | 未过分数门槛时 |
| --- | --- | ---: | ---: | ---: | --- |
| L3 · G1-6-11 日常全量 | `--g1-6-11 --compressed-10plus3` | 10 | 3 | 49 | 记录并继续 |
| L3 · Deformable DETR 同预算对照 | `--full-10plus3 --method control`，不带 `--training-panels` | 10 | 3 | 49 | 记录并继续 |
| L4 · G1-6-11 论文正式全量 | `--g1-6-11` | 50 | 20 | 260 | 停止 |
| G1-5 原配方压缩全量 | `--g1-5 --compressed-10plus3` | 10 | 3 | 49 | 停止 |
| G1-5 原配方正式全量 | `--g1-5` | 50 | 20 | 260 | 停止 |
| G1-5 微调时长消融 | `--g1-5 --ablation-50plus3` | 50 | 3 | 209 | 记录并继续 |
| L3 · 旧版 G1-6-11 入口 | `--full-10plus3 --method discovery`，不带 `--training-panels` | 10 | 3 | 49 | 记录并继续 |

### G1-6-11 的两种预算如何对齐

- **数据与初始化**。使用各协议完整的作者划分和通过核验的 schema-3 manifest，从 DINO ResNet-50 独立初始化。保持 `--recipe ow-detr-paper`、seed 42、两张 RTX 3090、每卡 batch 1 和 activation checkpointing。
- **训练方法**。Task 1 使用 matched 实例迁移、focal 打分和 G1-6-11 的提议框尺寸均衡、层级对齐与同类排序损失。尺寸权重只由本任务已释放的训练框计算。Task 2–4 继承上一任务检测器权重，沿用 G1-5 的 GNN 校准、路由适配器、解码器和框头更新。增量期蒸馏旧类，均衡微调期从该任务增量末轮蒸馏新类。
- **优化与评估**。增量期主学习率和骨干学习率分别为 `5e-5`、`5e-6`，微调期分别为 `1.5e-5`、`5e-7`。`lr_drop` 和 `eval_interval` 沿用阶段末轮规则，压缩后分别随阶段长度取 10 或 3。没有额外的第 8 轮降学习率。
- **停止条件**。10+3 在累计第 10、23 轮只记录与[协议门槛](../tools/owod/run_benchmark.py)的差距，继续完成 Task 3、4。50+20 仍在第 50、120 轮检查，任一指标未严格超过门槛即停止，保留实际端点、权重和 `g1_6_11_stopped.json`。训练失败、权重缺失或端点记录无效时均须停下排查。

`--g1-5` 保留旧方法的 Task 1 重复未知框 IoU 阈值 0.5。`--full-10plus3 --method discovery` 保留旧版 G1-6-11 的连续训练行为，`--full-10plus3 --method control` 训练本地 Deformable DETR 对照。各方法、日程与提前停止策略均独立建目录，禁止混用权重。

### 10+3 如何比较与迭代

1. **配对**。M 和 S 各自训练主方法与对照。每对固定代码版本、完整作者划分、DINO 初始权重、seed、有效 batch、学习率日程和评测端点。两臂独立训练并沿各自的 checkpoint 链推进。只有主方法进行三次 GNN 校准。面板结果不能充当全量对照。
2. **比较**。核验每条链的七份 `endpoint.json` 和 `benchmark_complete.json`。按协议分别计算主方法减对照的差值，取 Task 1 增量末轮及 Task 2–4 均衡微调末轮，累计第 10、23、36、49 轮。Task 2–4 同时保留微调前的记录，用于区分增量学习和微调的影响。比率报百分点差，计数报原始差值，WI 与 A-OSE 越低越好。
3. **迭代**。按任务查找新类学习、旧类保持和未知目标发现的差距。证据不足时先做一次配对归因。在训练源留出集上预先确定单因素假设、对照、预算、通过条件和止损条件，再做同预算验证。按验证结果记录保留、修改或停止的理由，并将下一项可检验实验写回唯一队列。作者测试集仅供固定端点报告与只读归因，不参与选型。每轮执行以队列中的实际授权为准。

## 实验分级与结果边界

| 层级 | 适用问题 | 输入与入口 | 可以得出的结论 |
| --- | --- | --- | --- |
| L0 离线诊断 | 误差来自定位、打分还是截断 | 已有评估缓存、预测或冻结权重，见 [diagnostics](../tools/owod/diagnostics/) 中的 `probe_*.py`、`replay_*.py` | 给出可验证的解释，不能推断重新训练后的 AP |
| L1 机制验证 | 损失、梯度、GNN 和路由是否生效 | [local_transition_check.py](../tools/owod/local_transition_check.py) 的 `--steps`、`--task2-steps`、`--finetune-steps` | 确认短程行为和数值稳定性 |
| L2 快筛 | 单项改动是否改善相同端点 | [run_screening.py](../tools/owod/run_screening.py) 默认 2,000 张训练图、400 张验证图，8+4 轮，或固定父权重做单阶段比较 | 在相同数据、种子、父权重和预算下比较候选 |
| L3 压缩全量 | 完整作者数据上短日程的表现 | 10+3，完整作者划分，不带 `--training-panels` | 只报告该配方已核验的压缩端点 |
| L4 论文正式全量 | 锁定候选能否达到论文目标 | 同一方法的 50+20 完整链 | 同一候选在 M、S 两套协议上分别报告正式结果 |

L2 子集筛选使用 `--owod-screening`。复用共同的 Task 1 父权重时配对提供 `--screen-shared-task1` 和 `--screen-shared-gnn`。`--task1-only` 仅适用于独立的全量 Task 1 诊断，不能与子集筛选或共享父权重组合。

**训练源留出面板验证（training-source panels）** 使用 `--full-10plus3 --training-panels SEAL_PATH SHA256`。已知类留出图和未知代理图来自训练源，训练、微调和校准均排除封存面板。该模式单独报告，不能标为 L3 或作者测试集结果。主方法与对照只比较同协议、同面板、同阶段的已验收端点。单独完成 Task 2 的学习率消融只支持 Task 2 的结论。

用独立训练源留出集选择超参数和候选。作者测试集只用于固定端点验收与只读归因。按[协议说明](owod-benchmarks.md)报告适用的 Previous、Current、Known AP50，M 使用 VOC 积分，S 使用 VOC2007 11 点。Task 1–3 同时报 U-Recall、H-Score、WI@recall=0.8 和 A-OSE，Task 4 无未知指标。

## 预览 G1-6-11 压缩全量计划

在 Linux 仓库根目录，激活 `tree-detr` 环境并按[数据指南](data-preparation.md)核验清单、图像和预训练权重。以下命令只打印 M 的计划，不启动训练。

```bash
python tools/owod/run_benchmark.py \
  --g1-6-11 --compressed-10plus3 \
  --method discovery --instance-mode matched --discovery-scoring focal \
  --recipe ow-detr-paper --manifest data/owod/m-owodb/split_manifest.json \
  --backbone-weights pretrained/dino_resnet50.pth \
  --output-dir exps/owod/g1-6-11-m-10plus3 \
  --nproc-per-node 2 --batch-size 1 --num-workers 4 \
  --seed 42 --activation-checkpointing --dry-run
```

预览同预算对照时，将前两行方法参数整体换为 `--full-10plus3 --method control`，并使用独立输出目录。预览 S 时同时更换 manifest 和输出目录。预览论文正式链时保留 `--g1-6-11`，去掉 `--compressed-10plus3` 并另选 50+20 目录。微调时长消融 `--ablation-50plus3` 仅适用于 `--g1-5`。启动、结果目录和日志见 [OWOD 入口说明](../tools/owod/README.md#four-task-training-schedules)。

每种日程独立建目录。轮数改变会改变更新次数和后续任务的父权重，禁止跨日程加载 checkpoint。10+3 成绩可作为注明预算的草稿结果，不能换算为 50+20 成绩。已有作业按原 commit、原计划和原目录续训，历史 50+3 的用途以当时记录为准。

## 在哪里查下一项实验

本页说明里程碑、配方和评测口径。本地[实验队列 `output/analysis/roadmap-g1-20261209.json`](../output/analysis/roadmap-g1-20261209.json) 的 `milestone_one` 记录第一阶段目标，`ordered_tasks` 和 `current_priority` 记录实验顺序、前置条件和授权范围。目标修订、新增配方、历史笔记和预览命令均不授予启动权限。

`tree-detr-experiments` Skill 负责巡检、验收和更新规则。`next-check.json` 与 `optimization-next.json` 记录运行状态并指向同一版队列。核对路径、`updated_at` 和 SHA-256 后按 `run_id` 查证据。`output/analysis/` 是本地忽略目录，单独的 Git 检出不包含运行账本。
