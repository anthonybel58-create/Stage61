"""Paired differences, resampling complete physical seeds across profiles and weights."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scripts.compare_b05 import KEY, ARMS, TEST


def main(out):
    x = pd.read_csv(out / 'episodes.csv')
    d = pd.read_csv(out / 'decisions.csv.gz')
    idx = KEY + ['arm']
    expected = pd.MultiIndex.from_product([range(995000, 995032), TEST, [11, 29], ARMS], names=idx)
    assert x.set_index(idx).index.sort_values().equals(expected.sort_values())
    assert x.groupby(KEY).total_kg.nunique().eq(1).all()
    assert d.groupby(idx).size().sort_index().equals(x.set_index(idx).decisions.sort_index())
    summary, ci = [], []
    draws = np.random.default_rng(61).integers(0, 32, (10000, 32))
    metrics = ['timely_kg', 'safe_pct', 'violation', 'batches', 'deficit', 'safe_kg', 'completed']
    for group in ['all', *TEST, '11', '29']:
        def part(frame):
            if group == 'all':
                return frame
            return frame[frame.weight == int(group)] if group.isdigit() else frame[frame.profile == group]
        data = {}
        times = part(d)
        for arm in ARMS:
            g = part(x)
            g = g[g.arm == arm].set_index(KEY).sort_index()
            data[arm] = g
            ms = times[times.arm == arm].ms
            totals = g[['total_kg', 'timely_kg', 'safe_kg', 'violation', 'batches', 'severe',
                        'unsafe_minutes', 'deficit', 'started', 'completed', 'decisions']].sum()
            summary.append(dict(group=group, arm=arm, n=len(g), **totals.to_dict(),
                                peak=g.max_deficit.max(), mean_pct=g.safe_pct.mean(),
                                pct=100*g.timely_kg.sum()/g.total_kg.sum(),
                                p50=ms.median(), p95=ms.quantile(.95)))
        for a, b in [('v05', 'v04'), ('stress', 'v04'), ('v05', 'stress')]:
            diff = data[a][metrics] - data[b][metrics]
            if group == 'all':
                diff.to_csv(out / f'{a}_minus_{b}.csv')
            for m in metrics:
                z = diff[m]
                means = z.groupby(level='seed').mean().to_numpy()
                lo, hi = np.quantile(means[draws].mean(axis=1), [.025, .975])
                ci.append(dict(group=group, arm=a, control=b, metric=m, mean=z.mean(),
                               low=lo, high=hi, lower=(z < -1e-9).sum(),
                               same=(z.abs() <= 1e-9).sum(), higher=(z > 1e-9).sum()))
    pd.DataFrame(summary).to_csv(out / 'summary.csv', index=False)
    pd.DataFrame(ci).to_csv(out / 'intervals.csv', index=False)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
