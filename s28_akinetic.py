"""Post hoc check (no frozen setting is changed).

D1) Coverage, circular-shift chance and p of D3 and D4 for kinetic and akinetic development episodes (cross-validated cues),
    for all episodes, episodes of at least 4 s and episodes below 4 s.
D2) FoG-STAR severity types with their own chance levels (frozen controllers).
D3) Signal description: band power, energy gate, FI, and why episodes were missed.
Outputs: s28_kinetic_akinetic.csv, s28_fogstar_types.csv, s28_signal.csv
"""
import os
import numpy as np
import pandas as pd
import fi_config as C
import fi_core as K
from s5_report import episode_labels
from s24_reproduce_d3 import (D3, D4, CHOSEN, FROZEN, MAIN, test_pool, dev_pool, dev_folds, frozen_cue, offsets, observed_fraction,
                              shifted_fraction, test_vs_chance, durations, save)


def signal(pool, cue, cfg_of, groups, ds):
    fi, tot = pool.F[:, 0].astype(float), pool.F[:, 1].astype(float)
    loc, frz = tot - np.log1p(np.exp(fi)), tot - np.log1p(np.exp(-fi))
    free = pool.score & ~pool.target
    base = {s: np.median(tot[(pool.subject == s) & free]) if ((pool.subject == s) & free).any() else np.nan for s in np.unique(pool.subject)}
    dur, cov = durations(pool), observed_fraction(pool, cue) > 0
    n = len(dur)
    A = np.full((n, 9), np.nan)
    for i, (a, b) in enumerate(zip(pool.ep_start, pool.ep_end)):
        cfg = cfg_of(a)
        s = slice(a, b + 1)
        g = tot[s] > cfg["g"]
        x = K.moving_average(pool.F[pool.rec_start[a]:b + 1, 0], np.zeros(b + 1 - pool.rec_start[a], int), cfg["k"])[-(b + 1 - a):]
        A[i] = [np.median(tot[s]), np.median(loc[s]), np.median(frz[s]), np.median(fi[s]), 1 - g.mean(),
                np.median(tot[s]) - base[pool.subject[a]], (~g).all(), (x > cfg["on"]).any(), ((x > cfg["on"]) & g).any()]
    rows = []
    for name, m in groups:
        miss = m & ~cov
        q = np.nanmedian(A[m], axis=0)
        rows.append(dict(dataset=ds, type=name, episodes=int(m.sum()), patients=len(np.unique(pool.subject[pool.ep_start[m]])),
                         median_duration=np.median(dur[m]), pct_ge4s=100 * np.mean(dur[m] >= 4), log_total_power=q[0], log_loco_power=q[1],
                         log_freeze_power=q[2], log_fi=q[3], power_vs_patient_baseline=q[5], pct_gate_closed_half=100 * np.mean(A[m, 4] >= 0.5),
                         pct_gate_closed_all=100 * np.mean(A[m, 6]), missed=int(miss.sum()),
                         missed_fi_never_above_on=int((miss & (A[:, 7] == 0)).sum()),
                         missed_fi_above_on_but_gate_closed=int((miss & (A[:, 7] == 1) & (A[:, 8] == 0)).sum()),
                         missed_other=int((miss & (A[:, 8] == 1)).sum())))
    return rows


def main():
    events = pd.read_csv(os.path.join(C.PREP, "events_fi.csv"))
    rows, sig = [], []
    for ds in ("tdcsfog", "defog"):
        pool, z = dev_pool(ds), dev_folds(ds)
        _, kin = episode_labels(pool, events)
        print(ds, "episodes without a motor label:", int((kin == "unlabelled").sum()))
        off, dur = offsets(pool), durations(pool)
        for det in (D3, D4):
            cue = z[det + "__10"].astype(bool)
            hit, ch = observed_fraction(pool, cue) > 0, shifted_fraction(pool, cue, off) > 0
            for k in ("kinetic", "akinetic"):
                for st, m in [("all", dur >= 0), (">=4 s", dur >= 4), ("<4 s", dur < 4)]:
                    mm = m & (kin == k)
                    rows.append(dict(dataset=ds, detector=det, type=k, stratum=st, patients=len(np.unique(pool.subject[pool.ep_start[mm]])),
                                     median_duration=np.median(dur[mm]) if mm.any() else np.nan, **test_vs_chance(hit, ch, mm)))
        fold = z["fold"]
        sig += signal(pool, z[D3 + "__10"].astype(bool), lambda a: CHOSEN[ds][D3 + "|10"][fold[a]],
                      [(k, kin == k) for k in ("kinetic", "akinetic")], ds)
    save(rows, "s28_kinetic_akinetic.csv")
    pool = test_pool("prepared_fi_external", "fogstar")
    sev = np.array([np.bincount(pool.task[a:b + 1].clip(0)).argmax() for a, b in zip(pool.ep_start, pool.ep_end)])
    off, dur = offsets(pool), durations(pool)
    names = {1: "shuffling", 2: "trembling", 3: "akinesia"}
    print("severity codes:", dict(zip(*np.unique(sev, return_counts=True))))
    rows = []
    for det in (D3, D4):
        cue = frozen_cue(pool, "lab", det)
        hit, ch = observed_fraction(pool, cue) > 0, shifted_fraction(pool, cue, off) > 0
        for c, k in names.items():
            for st, m in [("all", dur >= 0), (">=4 s", dur >= 4)]:
                mm = m & (sev == c)
                rows.append(dict(detector=det, type=k, stratum=st, patients=len(np.unique(pool.subject[pool.ep_start[mm]])),
                                 median_duration=np.median(dur[mm]) if mm.any() else np.nan, **test_vs_chance(hit, ch, mm)))
    save(rows, "s28_fogstar_types.csv")
    sig += signal(pool, frozen_cue(pool, "lab", D3), lambda a: FROZEN["lab"][D3][MAIN], [(k, sev == c) for c, k in names.items()], "fogstar")
    save(sig, "s28_signal.csv")


if __name__ == "__main__":
    main()
