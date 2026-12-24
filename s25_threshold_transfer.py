"""Post hoc check (no frozen setting is changed).

A1) Test sets, frozen thresholds: false alarms per hour and false-cue time of every test patient for D3, D4, D5, GBT,
    with the number of patients within 10 FA/h and within 20% false-cue time.
A2) Development data only: calibration without retraining. One offset per patient shifts the on and off thresholds of D3.
    offset = lam * (Q_patient - Q_reference), where Q is a quantile of the smoothed log FI in gate-open, freeze-free signal.
    Q_patient uses the first 1, 2 or 3 min of freeze-free signal; Q_reference is the median over training-fold patients.
    Only recordings that were not touched by the 3-min calibration are evaluated, for all lengths. Recording order is
    arbitrary in the public data, so results are averaged over N_ORDER random orders. Fixed and calibrated thresholds are
    compared along the whole trade-off curve (a global offset d added to every patient) at the same false-alarm rate
    and at the same false-cue time. The rule (Q, lam) is chosen on the other folds. No calibration is applied to test sets.
Outputs: s25_patient_transfer.csv, s25_transfer_summary.csv, s25_calibration_dev.csv, s25_calibration_choice.csv
"""
import os
import json
import pickle
import numpy as np
import pandas as pd
from scipy.stats import poisson
import fi_config as C
import fi_core as K
import fi_select as S
from s24_reproduce_d3 import (SETS, LABEL, D3, D4, D5, GBT, CHOSEN, DATA, MAIN, test_pool, dev_pool, dev_folds,
                              frozen_cue, save)

GRID = np.round(np.arange(-3.0, 3.0001, 0.05), 2)
SWEEP = np.round(np.arange(-1.0, 1.0001, 0.05), 2)
RULES = [(q, lam) for q in (50, 90, 95) for lam in (0.5, 1.0)]
LENGTHS = [1, 2, 3]
N_ORDER = 40
N_BOOT = 1000


def part_a1():
    import fi2_features as F2
    from s11_v2_develop import score as v2_score
    v2 = json.load(open(os.path.join(C.OUT, "v2", "frozen_v2.json")))
    model = pickle.load(open(os.path.join(C.OUT, "v2", v2["model"]["file"]), "rb"))
    rows = []
    for folder, ds, ctx in SETS:
        pool = test_pool(folder, ds)
        recs = pd.read_csv(os.path.join(DATA, folder, "recordings.csv"))
        X, names, rec, fog, sc, ev, task, subj = F2.recordings_features(recs[recs.dataset == ds], os.path.join(DATA, folder))
        assert names == v2["features"] and (rec == pool.rec).all()
        cues = {n: frozen_cue(pool, ctx, n) for n in (D3, D4, D5)}
        cues[GBT] = S.apply(pool, v2_score(model, X), None, v2[ctx][MAIN])
        for name, cue in cues.items():
            for s in np.unique(pool.subject):
                m = pool.subject == s
                sp = pool.subset(m)
                r = K.evaluate(sp, cue[m])
                n = int(round(r["fa_per_h"] * sp.hours))
                rows.append(dict(dataset=ds, detector=name, subject=s, episodes=r["episodes"], scored_h=sp.hours,
                                 false_alarms=n, fa_per_h=r["fa_per_h"], false_cue_pct=r["false_on_%"],
                                 p_rate_above_10=poisson.sf(n - 1, 10.0 * sp.hours) if n else 1.0))
        print(ds, "patients done", flush=True)
    d = pd.DataFrame(rows)
    out = []
    for det in (D3, D4, D5, GBT):
        for ds in [s[1] for s in SETS] + ["ALL"]:
            g = d[(d.detector == det) & ((d.dataset == ds) | (ds == "ALL"))]
            ok1, ok2 = g.fa_per_h <= 10, g.false_cue_pct <= 20
            out.append(dict(dataset=ds, detector=det, patients=len(g), within_10fa=int(ok1.sum()), within_20pct=int(ok2.sum()),
                            within_both=int((ok1 & ok2).sum()), rate_clearly_above_10=int((g.p_rate_above_10 < 0.05).sum()),
                            zero_fa=int((g.false_alarms == 0).sum()), median_fa=g.fa_per_h.median(), max_fa=g.fa_per_h.max(),
                            median_false_cue=g.false_cue_pct.median(), max_false_cue=g.false_cue_pct.max(),
                            median_scored_min=60 * g.scored_h.median()))
    save(d, "s25_patient_transfer.csv")
    save(out, "s25_transfer_summary.csv")


def tables(ds):
    """per-recording counts for every total threshold shift, with each patient's own cross-validation settings"""
    pool, z = dev_pool(ds), dev_folds(ds)
    fold = z["fold"]
    rid = np.cumsum(pool.rec_first) - 1
    n_rec = rid[-1] + 1
    ep_rec = rid[pool.ep_start]
    free = pool.score & ~pool.target
    x = np.empty(len(rid), dtype=np.float64)
    for f, cfg in enumerate(CHOSEN[ds][D3 + "|10"]):
        v = np.where(pool.F[:, 1] > cfg["g"], K.moving_average(pool.F[:, 0], pool.rec_start, cfg["k"]), -np.inf)
        x[fold == f] = v[fold == f]
    T = np.zeros((len(GRID), n_rec, 3))
    for i, d in enumerate(GRID):
        cue = np.zeros(len(rid), bool)
        for f, cfg in enumerate(CHOSEN[ds][D3 + "|10"]):
            c = K.min_hold(K.hysteresis(x, cfg["on"] + d, cfg["off"] + d, pool.rec_first), pool.rec_end, cfg["hold"], pool.rec_first)
            cue[fold == f] = c[fold == f]
        if d == 0:
            assert (cue == z[D3 + "__10"]).all()
        _, cov, _, fa = K.evaluate(pool, cue, detail=True)
        T[i, :, 0] = np.bincount(ep_rec, cov, n_rec)
        T[i, :, 1] = np.bincount(rid[fa], minlength=n_rec)
        T[i, :, 2] = np.bincount(rid, cue & free, n_rec)
    first = np.where(pool.rec_first)[0]
    base = np.stack([np.bincount(ep_rec, minlength=n_rec), np.bincount(rid, pool.score, n_rec) * C.hop_s() / 3600,
                     np.bincount(rid, free, n_rec)], 1)
    return dict(T=T, base=base, subj=pool.subject[first], fold=fold[first],
                sig=[x[(rid == r) & free] for r in range(n_rec)])


def quantile(v, q):
    v = v[np.isfinite(v)]
    return np.percentile(v, q) if len(v) >= 20 else np.nan


def matched(cov, fa, fo, fa0, fo0):
    """highest coverage along the curve with FA/h <= fa0 (and false-cue time <= 20%), and coverage at false-cue time fo0"""
    fine = np.linspace(SWEEP[0], SWEEP[-1], 401)
    c, a, o = (np.interp(fine, SWEEP, v) for v in (cov, fa, fo))
    ok = (a <= fa0 + 1e-9) & (o <= 20)
    by_fa = c[ok].max() if ok.any() else np.nan
    j = np.argmax(ok * (c + 1e-6)) if ok.any() else 0
    order = np.argsort(o)
    return by_fa, np.interp(fo0, o[order], c[order]), fine[j]


def curve(num, den):
    return 100 * num[..., 0].sum(0) / den[:, 0].sum(), num[..., 1].sum(0) / den[:, 1].sum(), 100 * num[..., 2].sum(0) / den[:, 2].sum()


def part_a2():
    rows, choice = [], []
    zero = int(np.where(GRID == 0)[0][0])
    sw = np.array([int(np.where(GRID == d)[0][0]) for d in SWEEP])
    for ds in ("tdcsfog", "defog", "daphnet"):
        t = tables(ds)
        rng = np.random.RandomState(C.SEED)
        subs = np.unique(t["subj"])
        need = 3 * 60 / C.hop_s()
        qall = {(s, q): quantile(np.concatenate([t["sig"][r] for r in np.where(t["subj"] == s)[0]]), q)
                for s in subs for q in (50, 90, 95)}
        sfold = np.array([t["fold"][t["subj"] == s][0] for s in subs])
        ref = {(f, q): np.nanmedian([qall[s, q] for s, g in zip(subs, sfold) if g != f]) for f in range(5) for q in (50, 90, 95)}
        use, num, den, offs = [], [], [], []
        for s, f in zip(subs, sfold):
            rr = np.where(t["subj"] == s)[0]
            N = np.zeros((1 + len(LENGTHS) * len(RULES), len(SWEEP), 3))
            D, k, of = np.zeros(3), 0, []
            for _ in range(N_ORDER):
                o = rng.permutation(rr)
                n = np.cumsum([len(t["sig"][r]) for r in o])
                m = int(np.searchsorted(n, need)) + 1
                if m >= len(o):
                    continue
                cal, ev = np.concatenate([t["sig"][r] for r in o[:m]]), o[m:]
                k += 1
                D += t["base"][ev].sum(0)
                N[0] += t["T"][np.ix_(sw, ev)].sum(1)
                j = 1
                for L in LENGTHS:
                    for q, lam in RULES:
                        v = quantile(cal[:int(L * 60 / C.hop_s())], q)
                        d = 0.0 if np.isnan(v) else lam * (v - ref[f, q])
                        of.append(d)
                        i = np.clip(sw + int(round(d / 0.05)), 0, len(GRID) - 1)
                        N[j] += t["T"][np.ix_(i, ev)].sum(1)
                        j += 1
            if k:
                use.append((s, f))
                num.append(N / k)
                den.append(D / k)
                offs.append(np.array(of).reshape(k, -1).mean(0))
        num, den, fo = np.array(num), np.array(den), np.array([u[1] for u in use])
        z0 = int(np.where(SWEEP == 0)[0][0])

        def compare(idx, j):
            c0, a0, o0 = curve(num[idx, 0], den[idx])
            c1, a1, o1 = curve(num[idx, j], den[idx])
            f_fix = matched(c0, a0, o0, a0[z0], o0[z0])
            f_cal = matched(c1, a1, o1, a0[z0], o0[z0])
            return c0[z0], a0[z0], o0[z0], c1[z0], a1[z0], o1[z0], f_fix, f_cal

        allp = np.arange(len(use))
        for a, L in enumerate(LENGTHS):
            js = [1 + a * len(RULES) + b for b in range(len(RULES))]
            pick = {}
            for f in range(5):
                tr = allp[fo != f]
                g = [np.nan_to_num(compare(tr, j)[7][0] - compare(tr, j)[6][0], nan=-99) for j in js]
                pick[f] = js[int(np.argmax(g))]
                choice.append(dict(dataset=ds, minutes=L, fold=f, quantile=RULES[pick[f] - js[0]][0], lam=RULES[pick[f] - js[0]][1],
                                   training_gain_points=max(g)))
            nested = np.stack([num[i, pick[fo[i]]] for i in allp])
            for label, src in [("nested choice", nested)] + [("Q%d lam %.1f" % r, num[:, j]) for r, j in zip(RULES, js)]:
                def diff(idx):
                    c0, a0, o0 = curve(num[idx, 0], den[idx])
                    c1, a1, o1 = curve(src[idx], den[idx])
                    x0, x1 = matched(c0, a0, o0, a0[z0], o0[z0]), matched(c1, a1, o1, a0[z0], o0[z0])
                    return x1[0] - x0[0], x1[1] - x0[1], x1, c0[z0], a0[z0], o0[z0], c1[z0], a1[z0], o1[z0], x0
                r = diff(allp)
                bt = np.array([diff(rng.randint(0, len(allp), len(allp)))[:2] for _ in range(N_BOOT)])
                jd = int(np.argmin(np.abs(SWEEP - r[2][2])))
                pf = num[:, 0, z0, 1] / den[:, 1]
                pc = src[:, jd, 1] / den[:, 1]
                sf, sc = (100 * v / den[:, 2] for v in (num[:, 0, z0, 2], src[:, jd, 2]))
                rows.append(dict(dataset=ds, minutes=L, rule=label, patients=len(use), fixed_coverage=r[3], fixed_fa=r[4], fixed_false_cue=r[5],
                                 calibrated_coverage_raw=r[6], calibrated_fa_raw=r[7], calibrated_false_cue_raw=r[8],
                                 fixed_best_same_fa=r[9][0], calibrated_same_fa=r[2][0], gain_same_fa=r[0],
                                 lo=np.nanpercentile(bt[:, 0], 2.5), hi=np.nanpercentile(bt[:, 0], 97.5),
                                 gain_same_false_cue=r[1], lo_fc=np.nanpercentile(bt[:, 1], 2.5), hi_fc=np.nanpercentile(bt[:, 1], 97.5),
                                 fixed_patients_within_10=int((pf <= 10).sum()), calibrated_patients_within_10=int((pc <= 10).sum()),
                                 fixed_patients_within_both=int(((pf <= 10) & (sf <= 20)).sum()),
                                 calibrated_patients_within_both=int(((pc <= 10) & (sc <= 20)).sum())))
        print(ds, "calibration done", flush=True)
    save(rows, "s25_calibration_dev.csv")
    save(choice, "s25_calibration_choice.csv")


if __name__ == "__main__":
    import sys
    todo = sys.argv[1:] or ["a1", "a2"]
    if "a1" in todo:
        part_a1()
    if "a2" in todo:
        part_a2()
