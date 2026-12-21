# 参数来源与变更记录

[默认配置](../../configs/physical.json) 可独立修改。以下为首版，未取得实测数据。HJB-120 的 80 W 和 15 kPa 是选型参数，未换算成供氧。DO 监测设计量程 0–20 mg/L、精度 ±0.3、分辨率 0.01 mg/L，暂不模拟传感器误差。

|配置字段|默认值与单位|依据及用途|
|---|---|---|
|water_l / max_air_lpm|3000 L / 120 L/min|转运装备更新版 §4.3.1、4.3.3，约工作水体与最大排气量|
|ships / air_lpm|2 艘 / 90 L/min|情景假设，每船一舱，风量取上限 75%|
|capacity_kg / density_limit|100 kg / 30 kg/m³|假设，双限取小，默认最多 90 kg|
|load_kg_min / unload_kg_min|20 / 30 kg/min|冻结版 src/physics.py 的装卸分母，沿用为模拟吞吐|
|distance_m / speed_m_min|900 m / 100 m/min|假设，单程 9 min 处于原 7–10 min 量级|
|initial_do / saturation|7 / 8 mg/L|初值取基线区间中点，饱和值是假设|
|kla_min|0.06 min⁻¹|最大风量下的假设系数，需实箱复氧曲线拟合|
|demand_mg_kg_h|300 mg/(kg·h)|原模型 0.3 g/(kg·h) 换算，需按鱼种规格校准|
|handling_factor / travel_factor|1.4 / 1.1|装卸和去程应激倍数假设，排队取 1|
|threshold|5 mg/L|原版缺氧统计阈值，仅供仿真|
|reserve_mg|0 mg|默认关闭。备用氧试验每船 3000 mg，故意取小以测耗尽|
|limit_mg_min / efficiency / trigger|600 mg/min / 0.6 / 6 mg/L|备用氧瓶端限流、传质效率、启动点，全部为假设|

首版将固定净耗氧斜率改为逐分钟传质与呼吸分项，将静态作业时长改为质量流量和航距递推。仅把文献用于公式结构。试验输入的释放、截止、故障时刻由脚本显式设定，均非现场样本。修改参数时记录数值、单位、证据和演算版本。
