"""Original Stage 61 settings. Do not modify these values in baseline runs."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CHECKPOINTS=ROOT/'legacy'/'current'
H=150
F,G,C,K=10,7,14,8
GAMMA=.995
P={'normal':(15,2),'pause':(15,2),'large':(60,4),'long':(15,2),
   'large_shift':(60,4),'repeat':(15,4),'scale240':(240,4),'scale120':(120,4)}
TRAIN=['normal','pause','large','scale120']
TEST=['normal','pause','large','long','large_shift','repeat','scale240']
MODES=['frozen','base','credit','replan','compress','all','old_recovery','safe']

