"""Replay saved episodes. Use the unmodified pilot driver for the v04 arm."""
from pathlib import Path
import sys
import numpy as np
from scripts.compare_b05 import network, torch, pd, play, verify, KEY
from scripts.pilot_b04 import play as pilot


def main(out):
    verify()
    torch.set_num_threads(1)
    x = pd.read_csv(out / 'episodes.csv')
    d = pd.read_csv(out / 'decisions.csv.gz', dtype={'actions': str})
    nets = {w: network('replan', w) for w in (11, 29)}
    cursor = 0
    for row in x.itertuples(index=False):
        log = []
        args = row.profile, row.seed, row.weight
        net = nets[row.weight]
        if row.arm == 'v04':
            result = pilot(*args, 'full', net, log)
            trace = [(s, p, w, 'v04', t, n, a) for _, p, s, w, t, _, n, _, a in log]
        else:
            result = play(*args, row.arm, net, log)
            trace = [(s, p, w, arm, t, n, a) for s, p, w, arm, t, _, n, a in log]
        for field in x.columns:
            if field not in ('arm', 'profile'):
                np.testing.assert_allclose(result[field], getattr(row, field), rtol=1e-10, atol=1e-10)
        saved = d.iloc[cursor:cursor+len(log)][KEY + ['arm', 't', 'candidates', 'actions']]
        assert list(saved.itertuples(index=False, name=None)) == trace
        cursor += len(log)
    assert cursor == len(d)
    verify()
    print(f'OK: {len(x)} episodes and {cursor} decisions matched excluding latency. '
          'v04 replayed via scripts.pilot_b04.play(full).')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
