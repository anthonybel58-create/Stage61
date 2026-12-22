# Stage61 统一审核入口 · 任务依赖 DAG v1.0

**软件开发与验证完成，等待科研审核。** 本次将物理状态接入动态任务依赖图，分析延误、交付余量及生命保障边界。没有改变调度、通信、物理参数和网络，没有训练或开发 LDCR。未经审核不合并 main。

[验收报告及手算案例](dag/README.md) · [数学模型](dag/model.md) · [完整数据](dag/data/) · [物理环境 v1.1 历史入口](https://github.com/anthonybel58-create/Stage61/blob/stage61-physics-v1.1/reports/current_progress.md)

## 版本与提交

|审核项|定位|
|---|---|
|共同基线|stage61-rebuild-v1.0 · 9b66c8f|
|直接起点|stage61-physics-v1.1 · a7858d0216a843d1ca800a31eed5a809e98dec7d|
|分支|[feature/task-dependency](https://github.com/anthonybel58-create/Stage61/commits/feature/task-dependency/)|
|实验 Commit ID|[5222a75a5ed8be2da1a47e34270d6c9cccd3ed26](https://github.com/anthonybel58-create/Stage61/commit/5222a75a5ed8be2da1a47e34270d6c9cccd3ed26)|
|交接版本|[stage61-dag-v1.0](https://github.com/anthonybel58-create/Stage61/tree/stage61-dag-v1.0) · git rev-list -1 stage61-dag-v1.0 查询含本入口的提交|
|历史|5e70789 数学模型 · a0fed25 依赖图 · 6c6839d 氧期限 · 1a1b850 状态接口 · 17ae7e4 场景及验证 · 5222a75 原始数据和测试记录|

## 审核顺序

1. [任务图与时间递推](../src/dependency.py) · [动态氧期限与安全裕度](../src/life.py) · [只读统一接口](../src/task_analysis.py)。
2. [试验配置](../configs/dag.json) · [物理默认值](../configs/physical.json) · [参数依据](physics/parameters.md) · [场景和复现代码](../scripts/dag_validation.py)。
3. [场景汇总](dag/data/summary.csv) · [逐批判定](dag/data/jobs.csv) · [逐分钟物理轨迹](dag/data/minutes.csv) · [阶段节点](dag/data/nodes.csv) · [依赖边](dag/data/edges.csv) · [风险快照](dag/data/snapshots.csv) · [事件揭示后的预测修订](dag/data/revisions.csv) · [校验清单](dag/data/SHA256SUMS)。
4. [图测试](../tests/test_dependency.py) · [生命期限](../tests/test_life.py) · [接口测试](../tests/test_task_analysis.py) · [配对和手算](../tests/test_dag_trials.py) · [49 项测试记录](dag/tests.txt)。

## 关键证据与未完成事项

- 12 种场景 × 8 个固定种子，共 96 回合，544 批、2720 个阶段节点、28800 条船分钟。全量重复运行，并从 GitHub 新克隆实验提交复跑，原始数据和统计文件逐字节匹配。物理版 344 回合校验清单不变，原始基线 672 回合回归通过。
- 56 批在给定计划中出现低氧，其中 16 批按时交付。21 批仅在压力情景中出现负裕度。48 批未能在窗口内确定期限，保留空值。接收端暂停与组合故障同样累计延后 1528 批分钟，低氧暴露分别为 0 和 496 批分钟。
- 这些是给定任务与故障下的条件估计。2 min 额外缓冲、延长卸载的负载假设以及已知故障恢复时刻均需审核。没有标定实船传氧系数，不推断存活率。等待科研审核后再决定后续工作。

## 复现

Windows PowerShell，项目根目录，Python 3.13.5。已有 .runtime 时跳过安装，输出目录使用尚未存在的路径。

    git switch --detach stage61-dag-v1.0
    py -3.13 -m venv .runtime
    .\.runtime\Scripts\python.exe -m pip install -r requirements.txt
    $py = '.\.runtime\Scripts\python.exe'
    & $py -B -m unittest -v
    & $py -B -m scripts.dag_validation runs/dag-review
    git diff --no-index -- reports/dag/data/SHA256SUMS runs/dag-review/SHA256SUMS
    & $py -B -m scripts.validate_physics runs/physical-review
    git diff --no-index -- reports/validation_v11/SHA256SUMS runs/physical-review/SHA256SUMS
    & $py -B -m scripts.regression

清单相同则 diff 无正文。基线脚本输出目录内 comparison.csv 的 mismatch 列应全部为空。
