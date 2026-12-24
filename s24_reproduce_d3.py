"""Post hoc check. Shared helpers and reproduction check (no frozen setting is changed).

Every script from s24 onwards imports this module. The prepared data are read from FI_DATA_ROOT (read only);
outputs go to results_fi/posthoc of this clone. Run as a script it recomputes the published D3 results on the
five test sets and stops with an error if any value differs from results_fi/v2/v2_test_results.csv.
Output: results_fi/posthoc/s24_reproduction.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import fi_config as C
import fi_core as K
import fi_select as S

DATA = os.environ.get("FI_DATA_ROOT", ".")
CACHE = os.environ.get("FI_CACHE", "")
C.PREP = os.path.join(DATA, "prepared_fi")
OUT = os.path.join(C.OUT, "posthoc")
D3, D4, D5, GBT = "D3_FI_gate_smooth_hyst", "D4_D3_plus_arrest", "D5_LR_hyst", "V2_GBT_hyst"
SETS = [("prepared_fi_test", "kaggle_test_tdcsfog", "lab"), ("prepared_fi_test", "kaggle_test_defog", "home"),
        ("prepared_fi_external", "fogstar", "lab"), ("prepared_fi_external", "multimodal", "lab"),
        ("prepared_fi_external", "stanford", "lab")]
LABEL = {"kaggle_test_tdcsfog": "Lab", "kaggle_test_defog": "Home", "fogstar": "FoG-STAR",
         "multimodal": "Multimodal", "stanford": "Stanford", "tdcsfog": "tDCS-FoG", "defog": "DeFOG", "daphnet": "Daphnet"}
EXTERNAL = ["fogstar", "multimodal", "stanford"]
FROZEN = json.load(open(os.path.join(C.OUT, "frozen", "frozen_fi.json")))
CHOSEN = json.load(open(os.path.join(C.OUT, "chosen_configs.json")))
MAIN = "%g" % C.MAIN_BUDGET


def test_pool(folder, ds):
    path = os.path.join(CACHE, "pool_%s.npz" % ds) if CACHE else ""
    if path and os.path.exists(path):
        z = np.load(path)
        return K.Pool(z["F"], z["fog"], z["score"], z["ev"], z["task"], z["rec"], z["subject"])
    recs = pd.read_csv(os.path.join(DATA, folder, "recordings.csv"))
    recs = recs[recs["dataset"] == ds]
    F, fog, sc, task, rec, subj = [], [], [], [], [], []
    for r in recs.itertuples():
        z = np.load(os.path.join(DATA, folder, r.rec + ".npz"))
        f, idx = K.hop_features(z["acc"].astype(np.float64))
        F.append(f)
        fog.append(z["fog"][idx])
        sc.append(z["score"][idx].astype(bool))
        task.append(z["task"][idx])
        rec.append(np.full(len(idx), r.rec, dtype=object))
        subj.append(np.full(len(idx), str(r.subject), dtype=object))
    cat = np.concatenate
    F, fog, sc, task = cat(F), cat(fog), cat(sc), cat(task)
    rec, subj = cat(rec).astype(str), cat(subj).astype(str)
    ev = np.full(len(rec), -1, np.int16)
    if path:
        np.savez(path, F=F, fog=fog, score=sc, ev=ev, task=task, rec=rec, subject=subj)
    return K.Pool(F, fog, sc, ev, task, rec, subj)


def dev_pool(ds):
    z = np.load(os.path.join(C.PREP, "features_%s.npz" % ds), allow_pickle=True)
    return K.Pool(z["F"], z["fog"], z["score"].astype(bool), z["ev"], z["task"], z["rec"].astype(str), z["subject"].astype(str))


def dev_folds(ds):
    return np.load(os.path.join(C.OUT, "oof_%s.npz" % ds))


def frozen_cue(pool, ctx, name, cfg=None):
    if cfg is None:
        cfg = FROZEN[ctx][name][MAIN]
    s = pool.F[:, 0]
    if name == D5:
        p = json.load(open(os.path.join(C.OUT, "frozen", FROZEN[ctx]["lr_params"]["file"])))
        s = ((pool.F - np.array(p["mean"])) / np.array(p["scale"])) @ np.array(p["coef"]) + p["intercept"]
    return S.apply(pool, s, pool.F[:, 1], cfg)


def offsets(pool, n=None, seed=None):
    """offsets drawn in the same order as fi_core.surrogate"""
    n, seed = n or C.N_SHIFTS, C.SEED if seed is None else seed
    rng = np.random.RandomState(seed)
    starts = np.where(pool.rec_first)[0]
    lens = np.diff(np.concatenate([starts, [len(pool.rec)]]))
    off = np.zeros((n, len(starts)), dtype=np.int64)
    for i in range(n):
        for j, L in enumerate(lens):
            off[i, j] = rng.randint(1, L) if L > 1 else 0
    return starts, lens, off


def observed_fraction(pool, cue):
    cs = np.concatenate([[0], np.cumsum(cue.astype(np.int64))])
    return (cs[pool.ep_end + 1] - cs[pool.ep_start]) / (pool.ep_end - pool.ep_start + 1.0)


def shifted_fraction(pool, cue, off):
    """share of each episode with the cue on for every circular shift: shifts x episodes, identical to np.roll"""
    starts, lens, k = off
    cum = np.zeros(2 * len(cue) + len(starts), dtype=np.int64)
    base = np.zeros(len(starts), dtype=np.int64)
    p = 0
    for j, (a, L) in enumerate(zip(starts, lens)):
        base[j] = p
        x = cue[a:a + L].astype(np.int64)
        cum[p + 1:p + 2 * L + 1] = np.cumsum(np.concatenate([x, x]))
        p += 2 * L + 1
    rid = np.searchsorted(starts, pool.ep_start, side="right") - 1
    n = pool.ep_end - pool.ep_start + 1
    a = (pool.ep_start - starts[rid] - k[:, rid]) % lens[rid]
    return (cum[base[rid] + a + n] - cum[base[rid] + a]) / n.astype(float)


def test_vs_chance(hit, chance_hit, keep=None):
    keep = np.ones(len(hit), bool) if keep is None else keep
    if not keep.any():
        return dict(episodes=0)
    o = 100.0 * hit[keep].mean()
    c = 100.0 * chance_hit[:, keep].mean(axis=1)
    return dict(episodes=int(keep.sum()), covered=int(hit[keep].sum()), coverage=o, chance=c.mean(), gain=o - c.mean(),
                p=(1 + (c >= o - 1e-9).sum()) / (len(c) + 1.0))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        q[i] = run
    return q


def durations(pool):
    return (pool.ep_end - pool.ep_start + 1) * C.hop_s()


def save(rows, name):
    C.ensure(OUT)
    d = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    d.insert(0, "analysis", "post hoc")
    d.to_csv(os.path.join(OUT, name), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_rows", 500)
    print("\n" + name)
    print(d.drop(columns="analysis").round(3).to_string(index=False), flush=True)
    return d


def main():
    pub = pd.read_csv(os.path.join(C.OUT, "v2", "v2_test_results.csv"))
    pub = pub[pub.detector == D3].set_index("dataset")
    rows, bad = [], 0
    for folder, ds, ctx in SETS:
        pool = test_pool(folder, ds)
        cue = frozen_cue(pool, ctx, D3)
        r = K.evaluate(pool, cue)
        off = offsets(pool)
        t = test_vs_chance(observed_fraction(pool, cue) > 0, shifted_fraction(pool, cue, off) > 0)
        q = pub.loc[ds]
        row = dict(dataset=ds, episodes=t["episodes"], coverage=r["coverage_%"], published=q["coverage_%"], chance=t["chance"],
                   published_chance=q["coverage_chance"], p=t["p"], published_p=q["p_coverage"], timely=r["timely_%"],
                   published_timely=q["timely_%"], fa_per_h=r["fa_per_h"], published_fa=q["fa_per_h"],
                   false_cue=r["false_on_%"], published_false_cue=q["false_on_%"])
        pairs = [(row["coverage"], row["published"]), (row["chance"], row["published_chance"]), (row["p"], row["published_p"]),
                 (row["timely"], row["published_timely"]), (row["fa_per_h"], row["published_fa"]),
                 (row["false_cue"], row["published_false_cue"]), (row["episodes"], q["episodes"])]
        row["max_abs_difference"] = max(abs(a - b) for a, b in pairs)
        row["match"] = row["max_abs_difference"] < 1e-6
        bad += not row["match"]
        rows.append(row)
    d = pd.DataFrame(rows)
    d["p_holm"] = holm(d["p"])
    save(d, "s24_reproduction.csv")
    if bad:
        sys.exit("Reproduction mismatch in %d test set(s)" % bad)
    print("\nall five test sets reproduce the published D3 results")


if __name__ == "__main__":
    main()
