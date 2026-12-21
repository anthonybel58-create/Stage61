# Stage61 最新成果审核入口

## 物理环境 v1.0

**开发和验证已完成。** 目标是用可核对的设备、批次、作业与氧账建立独立仿真环境。已从 GitHub 重新克隆实验提交，运行单测、物理试验、独立核账和历史回归。未做实船标定、强化学习训练、通信或 LDCR 开发。

|审核项|定位|
|---|---|
|共同基线|stage61-rebuild-v1.0 · 9b66c8f8d5b2766e60f5a94001eedc56c859a50a|
|实验分支|[feature/physical-model](https://github.com/anthonybel58-create/Stage61/tree/feature/physical-model)，从基线直接分叉。未合并 main|
|实验代码与完整数据 Commit ID|[04aebd57ef5f62dd18e28ab52423003c57479d3a](https://github.com/anthonybel58-create/Stage61/commit/04aebd57ef5f62dd18e28ab52423003c57479d3a)|
|交接版本|[stage61-physics-v1.0](https://github.com/anthonybel58-create/Stage61/tree/stage61-physics-v1.0) 包含本入口。用 git rev-parse stage61-physics-v1.0^{commit} 查询交接提交|
|提交记录|[完整历史](https://github.com/anthonybel58-create/Stage61/commits/feature/physical-model/) · fc56614 数学模型与参数 · 2aed239 氧平衡 · 3b46894 作业与扰动 · 04aebd5 试验与核账|

## 审核顺序

1. [数学模型](physics/model.md)和[参数表](physics/parameters.md)区分转运箱设计值、公式依据及仿真假设。实装参考场景仅用空气曝气，独立备用氧只在 backup 试验中启用。
2. [配置](../configs/physical.json) · [舱内氧平衡](../src/tank.py) · [鱼批、设备与航程](../src/transfer.py)。加入载荷与密度双限、部分装卸、资源互斥、排队、返航、跨航次水质、设备故障和航行延误。
3. [实验设计](../scripts/physical.py) · [实际运行参数](physics/data/manifest.json) · [独立核账](../scripts/audit_physics.py) · [报告与新旧差异](physics/README.md)。
4. 原始数据按 seed 和 scenario 关联。[分钟表](physics/data/minutes.csv)再按 t、ship 查找，[批次表](physics/data/batches.csv)再按 job 查找。另见[回合表](physics/data/episodes.csv)、[统计汇总](physics/data/summary.csv)、[复跑轨迹摘要](physics/data/replay.csv)、[文件校验值](physics/data/SHA256SUMS)。
5. [氧测试](../tests/test_tank.py) · [作业测试](../tests/test_transfer.py) · [复现实验测试](../tests/test_physical_run.py) · [全部测试输出](physics/tests.txt) · [旧模型回归数据](physics/baseline.csv)。

## 结果与限制

27 项测试全部通过。7 种工况 × 4 个固定种子，共 28 回合、224 条鱼批记录、8400 条船舶分钟记录。独立核账通过。远端副本复跑后全部导出数据与 SHA-256 清单逐字节一致，旧版 672 条回归结果逐行一致。每个工况共 2350 kg 全部卸完。复合故障时 11 批低氧、暴露 161 批分钟，假设备用氧时为 7 批、96 批分钟。该小样本只用于工程验证。

每船暂按单箱、固定水量和温盐条件建模。缺少实船复氧曲线、物种耗氧数据及装卸吞吐实测值，结果不能推断鱼苗存活率。下一步先标定传质和耗氧，再决定多箱结构、任务依赖与通信接口。

## 复现

Windows PowerShell，仓库根目录。已有 .runtime 时略过环境安装两行。物理试验与核账仅需 Python 3.13 标准库，完整单测及历史回归需要原项目依赖。输出路径请用尚不存在的目录。

    git switch --detach stage61-physics-v1.0
    py -3.13 -m venv .runtime
    .\.runtime\Scripts\python.exe -m pip install -r requirements.txt
    $py = '.\.runtime\Scripts\python.exe'
    & $py -B -m unittest -v
    & $py -B -m scripts.physical --out runs/review01
    & $py -B -m scripts.audit_physics runs/review01
    git diff --no-index -- reports/physics/data/SHA256SUMS runs/review01/SHA256SUMS
    & $py -B -m scripts.regression

校验清单无差异时 git diff 无输出。历史回归输出目录内 comparison.csv 的 mismatch 列应全部为空。原模型的单回合入口见[根目录说明](../README.md)。
