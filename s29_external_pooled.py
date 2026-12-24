"""Post hoc check (no frozen setting is changed). D3 on the three external sets.

Episode level: coverage of the pooled 433 episodes against 1,000 circular shifts, drawn from one random stream over all recordings
(seed 42), so that offsets are independent between datasets. Repeated with every dataset left out in turn, with equal weight per
dataset and per patient, for other seeds, and at the 25% and 50% levels.
Patient level: patients above, below and exactly at chance; zero differences are reported and handled in three ways.
Outputs: s29_external_pooled.csv, s29_external_patients.csv, s29_external_patient_tests.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binom_test
import fi_config as C
import fi_core as K
from s24_reproduce_d3 import (SETS, EXTERNAL, LABEL, D3, D4, test_pool, frozen_cue, offsets, observed_fraction, shifted_fraction,
                              test_vs_chance, save)


def main():
    pools, cues = {}, {}
    for folder, ds, ctx in SETS:
        if ds in EXTERNAL:
            pools[ds] = test_pool(folder, ds)
    P = list(pools.values())
    cat = lambda k: np.concatenate([getattr(p, k) for p in P])
    pool = K.Pool(cat("F"), cat("fog"), cat("score"), cat("ev"), cat("task"), cat("rec"), cat("subject"))
    ds_ep = np.concatenate([np.full(len(p.ep_start), d) for d, p in pools.items()])
    subj = np.array(["%s|%s" % (d, s) for d, s in zip(ds_ep, pool.subject[pool.ep_start])])
    rows, prow, tests = [], [], []
    for det in (D3, D4):
        cue = np.concatenate([frozen_cue(p, "lab", det) for p in P])
        obs = observed_fraction(pool, cue)
        r = K.evaluate(pool, cue)
        for seed in ((C.SEED, 1, 2, 3, 4) if det == D3 else (C.SEED,)):
            ch = shifted_fraction(pool, cue, offsets(pool, seed=seed))
            for lab, f in [("any", lambda v: v > 0), ("25%", lambda v: v >= 0.25), ("50%", lambda v: v >= 0.5)]:
                if seed != C.SEED and lab != "any":
                    continue
                h, c = f(obs), f(ch)
                for name, m in [("pooled", ds_ep != "")] + [("without " + LABEL[d], ds_ep != d) for d in EXTERNAL] + [("only " + LABEL[d], ds_ep == d) for d in EXTERNAL]:
                    if seed != C.SEED and name != "pooled":
                        continue
                    rows.append(dict(detector=det, seed=seed, level=lab, set=name, weight="episode", patients=len(np.unique(subj[m])),
                                     **test_vs_chance(h, c, m), fa_per_h=r["fa_per_h"], false_cue=r["false_on_%"]))
                for w, key in [("dataset", ds_ep), ("patient", subj)]:
                    g = [key == u for u in np.unique(key)]
                    o, e = 100 * np.mean([h[m].mean() for m in g]), 100 * np.mean([c[:, m].mean(1) for m in g], axis=0)
                    rows.append(dict(detector=det, seed=seed, level=lab, set="pooled", weight="equal per " + w, patients=len(np.unique(subj)),
                                     episodes=len(h), coverage=o, chance=e.mean(), gain=o - e.mean(), p=(1 + (e >= o - 1e-9).sum()) / (len(e) + 1.0)))
            if seed == C.SEED:
                h, c = obs > 0, ch > 0
                rec_h = np.array([pool.score[(pool.subject == s.split("|")[1])].sum() * C.hop_s() / 3600 for s in np.unique(subj)])
                for s, hh in zip(np.unique(subj), rec_h):
                    m = subj == s
                    o, e = 100 * h[m].mean(), 100 * c[:, m].mean()
                    prow.append(dict(detector=det, dataset=s.split("|")[0], subject=s.split("|")[1], episodes=int(m.sum()), coverage=o, chance=e, gain=o - e,
                                     p=(1 + (100 * c[:, m].mean(1) >= o - 1e-9).sum()) / 1001.0, no_cue_in_recordings=bool(e == 0 and o == 0), scored_h=hh))
    d = pd.DataFrame(prow)
    for det in (D3, D4):
        for name, keep in [("pooled", d.dataset != "")] + [("without " + LABEL[x], d.dataset != x) for x in EXTERNAL] + [("only " + LABEL[x], d.dataset == x) for x in EXTERNAL]:
            g = d[(d.detector == det) & keep]
            v = np.where(np.abs(g.gain.values) < 1e-9, 0, g.gain.values)
            up, dn, ze = int((v > 0).sum()), int((v < 0).sum()), int((v == 0).sum())
            nz = v[v != 0]
            tests.append(dict(detector=det, set=name, patients=len(g), above=up, below=dn, at_chance=ze, at_chance_no_cue=int(g.no_cue_in_recordings.sum()),
                              patients_p05=int((g.p < 0.05).sum()), median_gain=np.median(v), median_gain_nonzero=np.median(nz),
                              sign_p_zeros_dropped=binom_test(up, up + dn, 0.5, alternative="greater"),
                              sign_p_zeros_against=binom_test(up, len(v), 0.5, alternative="greater"),
                              wilcoxon_zeros_dropped=wilcoxon(nz, alternative="greater").pvalue,
                              wilcoxon_pratt=wilcoxon(v, zero_method="pratt", alternative="greater").pvalue))
    save(rows, "s29_external_pooled.csv")
    save(d, "s29_external_patients.csv")
    save(tests, "s29_external_patient_tests.csv")


if __name__ == "__main__":
    main()
