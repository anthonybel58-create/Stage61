# 可选回归检查｜已有原型
既有检查记录（2026-12-15）；Python 3.13.5、NumPy 2.3.5、pandas 2.2.3、PyTorch 2.10.0+cpu。仅核验一个已保存权重的闭环回合，不代表全部训练复现。

在 `current/` 目录运行：
```python
import numpy as np, pandas as pd
import fish_stage61 as m
m.torch.set_num_threads(1)
e = m.Env(992100, 'normal', 'base')
net = m.load(11, 'base'); net.eval()
m.torch.manual_seed(1992100)
while not e.terminal:
    o=e.observe(); a,_=m.act(net,o,'sampled'); e.step(o,a)
r=e.result()
old=pd.read_csv('s61_eval_base_11_sampled.csv').query("seed == 992100 and profile == 'normal'").iloc[0]
for k in ['safe_pct','violation','productive_pct','oxygen_g','timely_kg','safe_kg','decisions']:
    assert np.isclose(r[k],old[k]), k
```
实际结果：safe_pct=33.46855983772819；violation=0；productive_pct=61；oxygen_g=32.77798487840469；timely_kg=330；safe_kg=812；decisions=28。七项均与存档一致。时间数据不要求逐值相同。尚未重新训练、尚未完整运行672个测试。

如确有需要，完整旧版重放命令（非必做）：`python run61.py`、`python summarize61.py`、`python timing61.py`。在副本中执行。训练：`python fish_stage61.py train base 11 8`（种子29为4次更新）；其他模式见README61。检查点仅保存网络参数，历史续训重置Adam，不能无损继续训练；新版须保存完整状态。历史依赖版本仅是此次复现环境，不是原训练环境的已证实版本。
