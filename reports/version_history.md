# Git版本和恢复方法

各阶段完整备份在仓库同级 Stage61_backups，文件名采用标签加打包机日期。表中版本可用 git rev-parse --short 标签名^{} 核对，发布后生成的完整清单见备份目录 version_history.csv。

|标签|提交|内容|验证|备份|
|---|---|---|---|---|
|stage61-original|9118a71|原始代码与历史权重、日志|清单通过|stage61-original-20261220.bundle|
|stage61-rebuild-v0.1|3d8e591|运行环境|原始回合通过|stage61-rebuild-v0.1-20261220.bundle|
|stage61-rebuild-v0.2|3ffa6e7|物理与资源模块|4项通过|stage61-rebuild-v0.2-20261220.bundle|
|stage61-rebuild-v0.3|66502a4|策略及训练入口|8项通过|stage61-rebuild-v0.3-20261220.bundle|
|stage61-rebuild-v0.4|f058619|双环境回归|9项测试及672回合通过|stage61-rebuild-v0.4-20261220.bundle|

没有远程仓库。完整 Bundle 含历史、权重与原始结果，不含可重新安装的 Python 虚拟环境和临时运行目录。单机本地备份仍存在磁盘故障风险。

