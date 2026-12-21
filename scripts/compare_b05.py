"""Prespecified matched comparison with a stress-only ablation."""
from time import perf_counter_ns
from scripts.simulate import directory, network, torch, act, pd
from scripts.original import verify
from configs.stage61 import TEST
from src.b04 import BEnv
from src.b05 import B05Env

ARMS = ['v04', 'stress', 'v05']
KEY = ['seed', 'profile', 'weight']


def play(p, seed, w, arm, net, log):
    e = BEnv(seed, p) if arm == 'v04' else B05Env(seed, p, arm == 'v05')
    torch.manual_seed(seed + 1000000)
    while not e.terminal:
        tick = perf_counter_ns()
        obs = e.observe()
        actions, _ = act(net, obs, 'sampled')
        ms = (perf_counter_ns() - tick) / 1e6
        log.append((seed, p, w, arm, e.t, ms, sum(len(o[4]) for o in obs),
                    ' '.join(map(str, actions))))
        e.step(obs, actions)
    return dict(e.result(), weight=w, arm=arm, batches=int(e.bad.sum()),
                severe=int(e.worst > 1 + 1e-9), started=int(sum(e.start >= 0)),
                completed=int(sum(e.done >= 0)))


def main():
    verify()
    torch.set_num_threads(1)
    out = directory()
    print(out, flush=True)
    rows, log = [], []
    models = {w: network('replan', w) for w in (11, 29)}
    for seed in range(995000, 995032):
        for i, p in enumerate(TEST):
            for w, net in models.items():
                j = (seed + i + w) % 3
                for arm in ARMS[j:] + ARMS[:j]:
                    rows.append(play(p, seed, w, arm, net, log))
        if (seed + 1) % 8 == 0:
            print(seed, len(rows), flush=True)
    x = pd.DataFrame(rows)
    d = pd.DataFrame(log, columns=KEY + ['arm', 't', 'ms', 'candidates', 'actions'])
    assert len(x) == 1344 and len(d) == x.decisions.sum()
    assert not x.duplicated(KEY + ['arm']).any()
    assert x.groupby(KEY).total_kg.nunique().eq(1).all()
    verify()
    x.to_csv(out / 'episodes.csv', index=False)
    d.to_csv(out / 'decisions.csv.gz', index=False)
    print(len(x), len(d))


if __name__ == '__main__':
    main()
