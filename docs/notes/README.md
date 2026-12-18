# 方法与实验记录

当前实验从[研发路线](../experiment-roadmap.md)和[协议说明](../owod-benchmarks.md)开始。下列记录保留当时的配置、观察和结论。复查旧实验时，按对应提交和运行计划核对路径、设备与参数。新作业按[项目约定](../../AGENTS.md)分配资源。

## 方法与数据

- [实例迁移设计](owod-instance-transfer-design.md) · [小目标宽高监督](owod-released-small-box-extent.md)
- [图路由适配](graph-routed-adaptation.md) · [未知发现与类别转化](owod-discovery-transition-design.md)
- [ORE 源码审计](ore-source-audit.md) · [M/S 协议核查](owod-protocol-audit.md)
- [小数据筛选](owod-screening.md) · [实验复盘](owod-experiment-review-20261119.md) · [变更记录](changelog.md)

## 诊断与对照

- [容量检查](owod-capacity-check.md) · [分支隔离](owod-isolation-check.md) · [学习能力诊断](owod-learning-diagnostics.md) · [新类监督与评分](owod-supervision-probe.md)
- Task 1 的[基础对照](owod-task1-control.md)、[低学习率](owod-task1-low-lr-optimization.md)、[combined 第 8 轮](owod-task1-combined-epoch8-analysis-20261113.md)和 [focal 跟进](owod-task1-focal-followup-20261113.md)
- Task 2 的[同父权重对照](owod-task2-comparison.md)与[最终检查](owod-task2-final-check.md)
- M-OWODB 的[可信背景实验](mowodb-background-experiment.md)、[纯检测对照](owod-control-mowodb-debug.md)与[输入响应分析](owod-control-mowodb-analysis-20261110.md)
- 四分之一学习率对照的[早期分析](owod-control-lr-quarter-analysis-20261111.md)与[第 8 轮分析](owod-control-lr-quarter-epoch8-analysis-20261111.md)

## 历史版本与运行环境

- Discovery [v4](owod-discovery-v4.md) · [v5](owod-discovery-v5.md) · [v6](owod-discovery-v6-debug.md) · [v7](owod-discovery-v7-debug.md) · [v8](owod-discovery-v8-debug.md) · [v5–v8 退化分析](owod-discovery-v8-analysis-20261110.md)
- [M-OWODB 全任务训练](owod-discovery-mowodb-full.md) · [双 RTX 3090](server-3090.md) · [A40](server-a40-mowodb.md)
- 运行优化 [v1](owod-runtime-optimization.md) · [v2](owod-runtime-optimization-v2.md) · [v3](owod-runtime-optimization-v3.md)
