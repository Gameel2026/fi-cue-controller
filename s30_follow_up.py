"""Post hoc: four follow-up checks on s25-s29 (no frozen setting is changed).

1) DeFOG rest false alarms of D3 by cross-validation fold and gate value, and with the frozen home settings.
2) Test patients who received no cue at all, among those within the selection limits.
3) Pooled external gain with a patient-level bootstrap interval (patients resampled within each dataset).
4) Home and laboratory latency: chance level of the freezing time left after the first cue sample.
Outputs: s30_rest_by_fold.csv, s30_no_cue_patients.csv, s30_external_bootstrap.csv, s30_time_left_chance.csv
"""
import os
import json
import numpy as np
import pandas as pd
import fi_config as C
import fi_core as K
from s5_report import task_group
from s24_reproduce_d3 import (SETS, EXTERNAL, D3, D4, CHOSEN, FROZEN, MAIN, test_pool, dev_pool, dev_folds, frozen_cue, offsets,
                              observed_fraction, shifted_fraction, durations, save)


def rest():
    code = {v: k for k, v in json.load(open(os.path.join(C.PREP, "task_codes.json"))).items()}
    pool, z = dev_pool("defog"), dev_folds("defog")
    r = np.array([t >= 0 and task_group(code[t]) == "Rest" for t in pool.task])
    rows = []
    fz = frozen_cue(pool, "home", D3)
    for label, cue in [("cross-validated", z[D3 + "__10"].astype(bool)), ("frozen home settings (in-sample)", fz)]:
        fa = K.evaluate(pool, cue, detail=True)[3]
        for f in list(range(5)) + ["all"]:
            m = np.ones(len(r), bool) if f == "all" else z["fold"] == f
            h = (r & pool.score & m).sum() * C.hop_s() / 3600
            n = int((r & m)[fa].sum())
            gate = FROZEN["home"][D3][MAIN]["g"] if "frozen" in label else (np.nan if f == "all" else CHOSEN["defog"][D3 + "|10"][f]["g"])
            rows.append(dict(cue=label, fold=f, gate=gate, rest_h=h, rest_false_alarms=n, rest_fa_per_h=n / h if h else np.nan,
                             patients_with_rest=len(np.unique(pool.subject[r & pool.score & m]))))
    save(rows, "s30_rest_by_fold.csv")


def nocue():
    rows, boot, left = [], [], []
    ext = []
    for folder, ds, ctx in SETS:
        pool = test_pool(folder, ds)
        off = offsets(pool)
        for det in (D3, D4):
            cue = frozen_cue(pool, ctx, det)
            s = np.unique(pool.subject)
            none = np.array([not cue[(pool.subject == u) & pool.score].any() for u in s])
            has = np.array([(pool.subject[pool.ep_start] == u).any() for u in s])
            rows.append(dict(dataset=ds, detector=det, patients=len(s), no_cue=int(none.sum()), with_episodes=int(has.sum()),
                             no_cue_with_episodes=int((none & has).sum())))
        cue = frozen_cue(pool, ctx, D3)
        obs, ch = observed_fraction(pool, cue) > 0, shifted_fraction(pool, cue, off) > 0
        g = pd.DataFrame(dict(ds=ds, s=pool.subject[pool.ep_start], o=obs, c=ch.mean(0))).groupby(["ds", "s"]).agg(n=("o", "size"), o=("o", "sum"), c=("c", "sum")).reset_index()
        ext.append(g)
        dur = durations(pool)
        rng = np.random.RandomState(C.SEED)
        starts, lens = off[0], off[1]
        rid = np.repeat(np.arange(len(starts)), lens)
        pos = np.arange(len(cue)) - starts[rid]

        def post(c):
            cs = np.concatenate([[0], np.cumsum(c)])
            nx = np.searchsorted(np.where(c)[0], pool.ep_start)
            w = np.concatenate([np.where(c)[0], [10 ** 9]])[nx]
            lo = np.maximum(pool.ep_start - pool.pre, pool.rec_start[pool.ep_start])
            m = (w <= pool.ep_end) & (cs[pool.ep_start + 1] - cs[lo] == 0)
            lat = (w[m] - pool.ep_start[m]) * C.hop_s()
            return (np.median(lat), np.median(dur[m]), np.median(dur[m] - lat), 100 * m.mean()) if m.any() else (np.nan,) * 4
        o = post(cue)
        c = np.array([post(cue[starts[rid] + (pos - off[2][i][rid]) % lens[rid]]) for i in range(C.N_SHIFTS)])
        left.append(dict(dataset=ds, latency=o[0], latency_chance=np.nanmean(c[:, 0]), duration=o[1], duration_chance=np.nanmean(c[:, 1]), time_left=o[2],
                         time_left_chance=np.nanmean(c[:, 2]), pct_episodes=o[3], pct_episodes_chance=np.nanmean(c[:, 3]),
                         p_pct=(1 + (c[:, 3] >= o[3] - 1e-9).sum()) / (C.N_SHIFTS + 1.0)))
    save(rows, "s30_no_cue_patients.csv")
    e = pd.concat(ext, ignore_index=True)
    rng = np.random.RandomState(C.SEED)
    for name, sets in [("external pooled", EXTERNAL)] + [(d, [d]) for d in e.ds.unique()]:
        a = []
        for _ in range(10000):
            k = np.concatenate([rng.choice(np.where(e.ds == d)[0], (e.ds == d).sum()) for d in sets])
            v = e[["n", "o", "c"]].values[k].sum(0)
            a.append(100 * (v[1] - v[2]) / v[0])
        g = e[e.ds.isin(sets)]
        boot.append(dict(set=name, patients=len(g), gain=100 * (g.o.sum() - g.c.sum()) / g.n.sum(), lo=np.percentile(a, 2.5), hi=np.percentile(a, 97.5),
                         share_of_resamples_above_0=np.mean(np.array(a) > 0)))
    save(boot, "s30_external_bootstrap.csv")
    save(left, "s30_time_left_chance.csv")


if __name__ == "__main__":
    rest()
    nocue()
