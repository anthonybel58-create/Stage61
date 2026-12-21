# Stage61 统一审核入口 · 物理环境 v1.1

**软件测试与复现验证已完成，等待科研审核。** 本阶段检查物理约束、故障恢复、单因素敏感性和新旧模型差异。未修改原物理参数、MAPPO、通信及调度代码，未训练，未进入 LDCR，未合并 main。

[阅读验收报告](validation_report.md) · [本轮全量实验数据](validation_v11/) · [历史 v1.0 审核入口](https://github.com/anthonybel58-create/Stage61/blob/stage61-physics-v1.0/reports/current_progress.md) · [原始基线验证说明](https://github.com/anthonybel58-create/Stage61/blob/stage61-rebuild-v1.0/reports/validation_report.md)

## 版本追溯

|内容|定位|
|---|---|
|共同基线|stage61-rebuild-v1.0 · 9b66c8f8d5b2766e60f5a94001eedc56c859a50a|
|上一版|stage61-physics-v1.0 · 1fcce76，原标签保留|
|分支|[feature/physical-model](https://github.com/anthonybel58-create/Stage61/commits/feature/physical-model/)|
|本轮实验 Commit ID|[e404fd68f285b8720eec5a0558c0b4ffe604c292](https://github.com/anthonybel58-create/Stage61/commit/e404fd68f285b8720eec5a0558c0b4ffe604c292)|
|交接版本|[stage61-physics-v1.1](https://github.com/anthonybel58-create/Stage61/tree/stage61-physics-v1.1)，包含报告和入口。执行 git rev-list -1 stage61-physics-v1.1 可定位交接提交|
|阶段提交|16de115 固定试验和约束检查 · ff5f4f5 单因素设计 · 17652c4 同任务配对 · e404fd6 全量试验及核账|

## 审核资料

- [设备与数学模型](physics/model.md) · [参数依据](physics/parameters.md) · [物理默认配置](../configs/physical.json) · [验收变量与故障时段](../configs/acceptance.json)。实际设备参考仅空气曝气，有限备用氧为假设。
- [舱内氧平衡](../src/tank.py) · [物理流程](../src/transfer.py) · [试验构造](../scripts/acceptance.py) · [冻结版适配器](../scripts/compare_physics.py) · [复跑及核账](../scripts/validate_physics.py)。
- [输入清单](validation_v11/inputs.json) · [分钟级压缩 CSV](validation_v11/minutes.csv.gz) · [批次](validation_v11/batches.csv) · [回合](validation_v11/episodes.csv) · [汇总](validation_v11/summary.csv) · [配对差](validation_v11/paired.csv) · [逐回合守恒误差](validation_v11/ledger.csv) · [校验值](validation_v11/SHA256SUMS)。
- [测试源码](../tests/) · [38 项测试结果](validation_tests.txt) · [已核对的 672 回合基线原始结果](physics/baseline.csv)。本轮本地与 GitHub 新克隆副本的回归输出均与原表逐行一致。

## 核心结果与待审事项

9 种场景、8 个固定种子，装卸速度分开扫描。328 个物理版回合和 16 个旧版回合重复验证通过，全部导出数据在 GitHub 克隆副本上逐字节复现。16 对实验共 128 批，船号、开工和交付时间均一致。长等待下旧版低氧 305 批分钟，物理版默认参数 0，物理版低风量场景 356。结果对供氧假设敏感。现有核账同时检查总量与每分钟作业速率，防止误差相互抵消。

本次通过仅适用于软件验收。尚缺工作风量、传氧系数、实船水量及鱼苗耗氧曲线的标定。请先审核参数范围与对照假设，再决定是否进行实测校准及后续研究。

## 复现步骤

Windows PowerShell，仓库根目录，Python 3.13.5。已配置 .runtime 时略过安装两行。输出目录必须为新路径。

    git switch --detach stage61-physics-v1.1
    py -3.13 -m venv .runtime
    .\.runtime\Scripts\python.exe -m pip install -r requirements.txt
    $py = '.\.runtime\Scripts\python.exe'
    & $py -B -m unittest -v
    & $py -B -m scripts.validate_physics runs/review11
    git diff --no-index -- reports/validation_v11/SHA256SUMS runs/review11/SHA256SUMS
    & $py -B -m scripts.regression

同一运行环境下校验清单无差异时 git diff 无输出。压缩库版本变化可能导致 gzip 字节不同，应进一步对比解压后的 CSV。回归脚本打印输出目录，检查 comparison.csv 中 mismatch 列均为空。
