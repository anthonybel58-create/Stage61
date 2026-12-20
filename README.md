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
