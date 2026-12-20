# 变更记录

- stage61-original 依据交接包清单逐文件校验，保存81个 current 文件及原始说明、协议和清单。

- stage61-rebuild-v0.1 原始权重11、normal 992100 回归通过，详见 reports/original.json。
- stage61-rebuild-v0.2 物理环境、共享资源、观测和奖励4项测试通过，详见 reports/physical.txt。
- stage61-rebuild-v0.3 8项测试通过，12个权重可用，单回合单更新训练冒烟通过。
- stage61-rebuild-v0.4 9项测试通过。两种核心策略共14个回合逐步核对，全部672回合与存档对照无差异，详见 reports/comparison.csv。
- stage61-rebuild-v1.0 稳定版通过回归及双场景启动检查，版本历史见 reports/version_history.md。
