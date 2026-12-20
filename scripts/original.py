"""Legacy integrity and reference smoke run. Never execute the old CSV writers."""
import csv, hashlib, sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LEGACY=ROOT/'legacy'
DATA=LEGACY/'current'
def verify():
    manifest=list(csv.DictReader((LEGACY/'MANIFEST.csv').read_text(encoding='utf-8-sig').splitlines()))
    records={r['relative_path']:r for r in manifest}
    files=[p for p in LEGACY.rglob('*') if p.is_file() and p.name!='MANIFEST.csv' and p.suffix!='.pyc']
    for path in files:
        item=records[path.relative_to(LEGACY).as_posix()]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError(path)
    assert len(files)==84 and len(list(DATA.glob('*.pt')))==12
    return len(files)

def smoke():
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(DATA))
    import fish_stage61 as m
    m.torch.set_num_threads(1)
    e=m.Env(992100,'normal','base')
    net=m.load(11,'base').eval()
    m.torch.manual_seed(1992100)
    while not e.terminal:
        o=e.observe()
        a,_=m.act(net,o,'sampled')
        e.step(o,a)
    r=e.result()
    old=m.pd.read_csv(DATA/'s61_eval_base_11_sampled.csv').query("seed==992100 and profile=='normal'").iloc[0]
    for k in r:
        if k!='profile':
            m.np.testing.assert_allclose(r[k],old[k],rtol=1e-10,atol=1e-10,err_msg=k)
    return {'verified':verify(),'python':sys.version.split()[0],'numpy':m.np.__version__,
            'pandas':m.pd.__version__,'torch':m.torch.__version__,'result':r}
if __name__=='__main__':
    verify()
    print(json.dumps(smoke(),default=lambda x:x.item(),indent=2))
