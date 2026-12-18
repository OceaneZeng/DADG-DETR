# 项目目录清理与归档建议

> 2026-12-18 已执行归档。274 个脚本移入 [diagnostics](../tools/owod/diagnostics/)，36 份文档移入[实验记录](notes/README.md)。训练、筛选和实例迁移入口及其共享依赖保留在顶层。下文保留原始清单，当前路径见[项目目录](project-layout.md)。

## 现状与问题

当前仓库核心流程可用，但顶层目录被大量历史诊断脚本与过程分析文档淹没：

- `tools/owod/` 共 **307** 个文件，其中 `probe_*`、`replay_*`、`audit_*`、`trace_*` 合计 **165** 个，另有大量阶段性 `run_m_task*.py`、`run_s_task*.py` 与旧 `.sh` 启动脚本。
- `docs/` 共 **40** 份 `.md` 文档，过程性 debug / 分析报告与当前主规范混放在一起。

## 清理原则

1. **优先归档，不急于物理删除**：保留代码可回溯性，避免误删被测试或历史实验记录引用的脚本。
2. **保护数据与成果**：严格保留磁盘上的 `data/`、`pretrained/`、`exps/`、有效 checkpoint 及实验记录（见 [AGENTS.md](../AGENTS.md)）。
3. **每次移动后跑通测试**：归档后通过 `tools/owod/tests/` 验证无断链或失效 import。

---

## 分步清理建议

### 一、`tools/owod/` 分层归档（收益最高）

在 `tools/owod/` 下新建 `diagnostics/`（或 `archive/`）子目录，将一次性诊断脚本移入归档，顶层只保留核心入口与共享模块：

- **建议保留在 `tools/owod/` 顶层**：
  - 数据与协议：`manage_data.py`、`prepare_benchmarks.py`、`prepare_protocol.py`、`prepare_ore.py`、`prepare_voc.py`、`download_data.py`、`benchmark_spec.py`、`protocol.py`、`strict_setting.py`
  - 训练与筛选入口：`run_benchmark.py`、`run_g1_5_formal.sh`、`screening_data.py`、`run_screening.py`、`local_transition_check.py`、`training_panels.py`、`panel_endpoint.py`
  - 核心辅助与环境检查：`cuda_preflight.py`、`server_cuda_check.py`、`validate_discovery.py`、`README.md`
- **建议移入 `tools/owod/diagnostics/`**：
  - `probe_*.py`、`replay_*.py`、`audit_*.py`、`trace_*.py`
  - 历史单任务/单轮实验脚本（`run_m_task*.py`、`run_s_task*.py`、`run_task*.py`、`run_discovery_*.sh` 等）
- **迁移前注意（测试引用清单）**：
  以下 4 个脚本当前被 `tools/owod/tests/` 直接 import，移动时需同步更新对应测试的 import 路径或暂留顶层：
  - `probe_discovery_checkpoint.py` ← `tests/test_discovery_checkpoint_probe.py`
  - `trace_m_task1_layer_coverage.py` ← `tests/test_m_task1_layer_coverage.py`
  - `trace_m_task1_unknown_misses.py` ← `tests/test_m_task1_unknown_misses.py`
  - `audit_server_workspace.py` ← `tests/test_workspace_audit.py`

### 二、`docs/` 文档归类

在 `docs/` 下新建 `docs/notes/`（或 `docs/archive/`），将阶段性过程报告与当前规范分开：

- **建议保留在 `docs/` 顶层**：
  - `experiment-roadmap.md`（研发与论文分级路线）
  - `owod-benchmarks.md`（M/S-OWODB 协议与评测口径）
  - `data-preparation.md`（数据准备指南）
  - `project-layout.md`（目录职责说明）
  - `cleanup-plan.md`（本清理计划，清理完成后可归档或删除）
- **建议移入 `docs/notes/`**：
  - 过程性 debug 与阶段分析报告：`owod-*-debug.md`、`owod-*-analysis-*.md`、`owod-discovery-v*.md`、`owod-control-*.md`、`owod-task*.md` 等。
  - 若需保留反向链接，注意同步检查 `AGENTS.md` 或 `tools/owod/README.md` 中的相对链接。

### 三、暂不建议清理的部分

1. **`run_benchmark.py` 中的历史 CLI 参数**：
   虽然参数较多（30+），但均带有安全默认值且部分测试依赖它们。日常参数已通过 [experiment-roadmap.md](experiment-roadmap.md) 收口，建议等论文定稿、不再回溯历史 run 后再统一精简代码。
2. **磁盘上的数据与实验产物**：
   `data/raw/`、`data/owod/`、`pretrained/`、`exps/` 保持原样；仅在磁盘紧张时手动清理确认废弃的 `tmp/` 与已失败的临时输出目录。
