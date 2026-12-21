> [最新物理环境成果、数据与复现入口](reports/current_progress.md) · 本分支保留以下冻结版说明。

# Stage 61 活鱼转运仿真

本项目独立恢复原始 Stage 61。原始代码、CSV 和权重放在 legacy/current，原始验证说明在 legacy/SMOKE_TEST.md。不要在原始目录运行写入程序。

Windows PowerShell，使用 Python 3.13.5。无需激活环境。

    py -3.13 -m venv .runtime
    .\.runtime\Scripts\python -m pip install -r requirements.txt
    .\.runtime\Scripts\python -B scripts/original.py


- stage61-rebuild-v0.1 原始权重11、normal 992100 回归通过，详见 reports/original.json。
- stage61-rebuild-v0.2 物理环境、共享资源、观测和奖励4项测试通过，详见 reports/physical.txt。
- stage61-rebuild-v0.3 8项测试通过，12个权重可用，单回合单更新训练冒烟通过。
- stage61-rebuild-v0.4 9项测试通过。两种核心策略共14个回合逐步核对，全部672回合与存档对照无差异，详见 reports/comparison.csv。

## 本机直接使用

双击 start.cmd 会运行正常基础策略和大规模局部重排，两个结果分别写入 runs 下的独立目录。首次在新电脑使用需要安装64位 Python 3.13、联网下载依赖。当前电脑已准备好 .runtime。建议按 requirements.lock 固定完整依赖。

    $py = '.\.runtime\Scripts\python.exe'
    & $py -B -m scripts.simulate --mode base --profile normal --seed 992100 --weight 11
    & $py -B -m scripts.simulate --mode replan --profile large --weight 11
    & $py -B -m unittest -v
    & $py -B -m scripts.regression

result.csv 为单回合指标，trace.csv 含决策时刻、船舶阶段、任务、候选、动作及奖励，run.json 为命令和软件环境。动作0为等待，正数为候选列表中从1开始的序号。船舶阶段0至5依次为空闲、装载、运输、排队、卸载、返航。trace 只记录决策时点，逐分钟状态见 Env.hist。safe_pct 是全程无违规且按时交付重量占全部释放重量的百分比。safe_kg 包含逾期的安全交付。

## 模块与接口

- configs/stage61.py 集中定义工况、时间窗、维度、折扣及权重位置。固定物理公式见 src/physics.py，重构阈值随原始逻辑保存在 src/environment.py。
- src/physics.py 负责动态释放、固定净耗氧、阶段推进与历史状态。src/resources.py 管理共用资源、动作仲裁和奖励。src/observations.py 读取公共滞后快照。实体沿用原始数组索引。
- src/environment.py 提供 Env(seed, profile, mode)。依次调用 observe()、step(obs,actions)，terminal 达到后用 result() 汇总。每个决策点调用一次 observe，避免重复累计候选数。
- src/algorithms.py 加载共享船舶策略、接收端策略与集中评价网络。src/training.py 保留更新循环，src/evaluation.py 计算指标。
- 脚本支持 --help。工况包括 normal、pause、long、large、large_shift、repeat、scale240，另保留训练用 scale120。动作采样默认 sampled。权重11和29可选。
- 可选单更新测试命令为 & $py -B -m scripts.train --mode base --weight 11 --updates 1 --episodes 1 。从原始第60阶段检查点开始，重置Adam，写入新目录。仅使用脚本入口，勿直接调用历史写入脚本。

## Git 恢复

在工作目录干净时按需执行单条命令。恢复分支适合保留当前成果。撤销时将 COMMIT_ID 替换成目标提交号。

    git tag --list
    git log --oneline --graph --all
    git switch --detach stage61-original
    git switch -c recovery/stage61-v0.2 stage61-rebuild-v0.2
    git revert COMMIT_ID
    git switch main

从备份在另一个空目录还原，可在仓库上一级执行以下命令。ZIP 用于快速运行，Git Bundle 用于保留历史。

    git clone -b main ./Stage61_backups/stage61-rebuild-v1.0-20261220.bundle Stage61-restored
    cd Stage61-restored
    .\start.cmd
- stage61-rebuild-v1.0 稳定版通过回归及双场景启动检查，版本历史见 reports/version_history.md。
