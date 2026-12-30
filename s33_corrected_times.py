"""Post hoc. Development results on DeFOG with the corrected event times (no frozen setting is changed).

The DeFOG archive (Zenodo, doi:10.5281/zenodo.12565292) holds the first version of the event times. A corrected
version was released on the contest platform in 2023 (see corrected_event_times/README.md). This script repeats the
development analyses on DeFOG with the corrected times. Folds, seeds, features and selection rule are the same.
The held-out and external tests are not run here.

Run s1_prepare.py, s2_features.py and s3_ladder.py on the archived data first. Then set the environment variables
  FI_DATA_ROOT      folder that contains prepared_fi/ (default: this folder)
  FI_OFFICIAL_ROOT  folder with the corrected contest files: events.csv and train/defog/<Id>.csv
  FI_WORK           folder for the relabelled data, kept outside the repository (default: ../fi_corrected_work)
and run
  python s33_corrected_times.py prepare     new labels and scored time, same signals and features
  python s33_corrected_times.py ladder      D0-D5
  python s33_corrected_times.py report      chance levels, tasks, FoG types, difference D3-D0
  python s33_corrected_times.py offset      patient-specific threshold offset
  python s33_corrected_times.py variants    window, freeze band and smoothing
  python s33_corrected_times.py gbt         gradient-boosted trees (all three development sets are used for training)
  python s33_corrected_times.py cnn         convolutional network
Outputs: results_fi/corrected_times/*.csv (aggregated values only).
"""
import os
import sys
import json
import shutil
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
DATA = os.path.abspath(os.environ.get("FI_DATA_ROOT", HERE))
OFFICIAL = os.environ.get("FI_OFFICIAL_ROOT", os.path.join(HERE, "contest_corrected"))
WORK = os.path.abspath(os.environ.get("FI_WORK", os.path.join(HERE, "..", "fi_corrected_work")))
PREP = os.path.join(WORK, "prepared_fi")
OUT = os.path.join(HERE, "results_fi", "corrected_times")
JOBS = int(os.environ.get("FI_JOBS", "4"))
os.environ["FI_DATA_ROOT"] = WORK
import fi_config as C
import fi_core as K
import fi_select as S

C.PREP = PREP
D3 = "D3_FI_gate_smooth_hyst"


def flag(x):
    return x.astype(str).str.lower().eq("true").to_numpy()


def save(rows, name):
    os.makedirs(OUT, exist_ok=True)
    d = pd.DataFrame(rows)
    d.insert(0, "event_times", "corrected")
    d.to_csv(os.path.join(OUT, name), index=False)
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200)
    print("\n" + name + "\n" + d.drop(columns="event_times").round(3).to_string(index=False), flush=True)


def prepare():
    """A sample at time t is FoG when Init <= t <= Completion of an event of the corrected list, and it is scored when
    the corrected file marks it as valid and within a task. Signals and features are copied from the archived data."""
    src = os.path.join(DATA, "prepared_fi")
    if os.path.abspath(src) == PREP:
        sys.exit("FI_WORK must differ from FI_DATA_ROOT")
    os.makedirs(PREP, exist_ok=True)
    z = np.load(os.path.join(src, "features_defog.npz"), allow_pickle=True)
    z = {k: z[k] for k in z.files}
    rec = z["rec"].astype(str)
    events = pd.read_csv(os.path.join(OFFICIAL, "events.csv"))
    missing = [i for i in np.unique(rec) if not os.path.exists(os.path.join(OFFICIAL, "train", "defog", i + ".csv"))]
    if missing:
        sys.exit("%d corrected files are missing in %s, for example %s.csv" % (len(missing), OFFICIAL, missing[0]))
    fog, ev, score = np.zeros(len(rec), np.uint8), np.full(len(rec), -1, np.int16), np.zeros(len(rec), bool)
    rows, uid = [], 0
    for i in np.unique(rec):
        q = pd.read_csv(os.path.join(OFFICIAL, "train", "defog", i + ".csv"), usecols=["Valid", "Task"])
        a = np.load(os.path.join(src, i + ".npz"))
        n, m = len(q), len(a["acc"])
        near = np.clip(np.round(np.arange(m) / C.FS * 100).astype(int), 0, n - 1)
        scored = (flag(q.Valid) & flag(q.Task))[near]
        lab, e64, t = np.zeros(n, np.uint8), np.full(m, -1, np.int16), np.arange(m) / float(C.FS)
        for x in events[events.Id == i].sort_values("Init").itertuples():
            lab[int(np.ceil(x.Init * 100 - 1e-6)):int(np.floor(x.Completion * 100 + 1e-6)) + 1] = 1
            e64[(t >= x.Init) & (t <= x.Completion)] = uid
            rows.append(dict(ev=uid, rec=i, dataset="defog", type=x.Type if isinstance(x.Type, str) else "NA",
                             kinetic=x.Kinetic, init_s=x.Init, end_s=x.Completion))
            uid += 1
        h = np.where(rec == i)[0]
        g = np.arange(len(h)) * C.HOP
        fog[h], ev[h], score[h] = lab[near][g], e64[g], scored[g]
        np.savez(os.path.join(PREP, i + ".npz"), acc=a["acc"], fog=lab[near], score=scored, ev=e64, task=a["task"])
    z.update(fog=fog, ev=ev, score=score)
    np.savez(os.path.join(PREP, "features_defog.npz"), **z)
    pd.DataFrame(rows).to_csv(os.path.join(PREP, "events_fi.csv"), index=False)
    shutil.copy(os.path.join(src, "task_codes.json"), PREP)
    r = pd.read_csv(os.path.join(src, "recordings.csv"))
    r[r.dataset == "defog"].to_csv(os.path.join(PREP, "recordings.csv"), index=False)
    print("recordings", len(np.unique(rec)), "scored hours %.2f" % (score.sum() * C.hop_s() / 3600))


def folds(pool):
    from sklearn.model_selection import GroupKFold
    sub = np.unique(pool.subject)
    perm = {s: i for i, s in enumerate(np.random.RandomState(C.SEED).permutation(sub))}
    g = np.array([perm[s] for s in pool.subject])
    return list(GroupKFold(n_splits=min(C.N_FOLDS, len(sub))).split(pool.F, groups=g))


def ladder_fold(f):
    from s3_ladder import LADDER, load_pool, fit_lr, lr_score
    C.PREP = PREP
    pool = load_pool("defog")
    m = np.zeros(len(pool.rec), bool)
    m[folds(pool)[f][0]] = True
    a, b = pool.subset(m), pool.subset(~m)
    sc, lr = fit_lr(a, C.SEED + f)
    lrs = (lr_score(sc, lr, a.F), lr_score(sc, lr, b.F))
    cues, chosen, base = {}, {}, None
    for name, level, uses_fi in LADDER:
        s = (a.F[:, 0], b.F[:, 0]) if uses_fi else lrs
        gate = a.F[:, 1] if uses_fi and level != "plain" else None
        cfgs = S.configs_for(level, s[0], gate, a.score, base=base)
        cfg = S.choose(S.run_grid(a, s[0], gate, cfgs), cfgs, C.MAIN_BUDGET)
        if level == "hyst" and uses_fi:
            base = cfg
        gate_te = b.F[:, 1] if level == "arrest" or gate is not None else None
        cues[name], chosen[name] = S.apply(b, s[1], gate_te, cfg), cfg
    return ~m, cues, chosen


def ladder():
    from s3_ladder import load_pool
    parts = Parallel(JOBS)(delayed(ladder_fold)(f) for f in range(C.N_FOLDS))
    n = len(load_pool("defog").rec)
    fold, cue = np.zeros(n, np.int8), {k: np.zeros(n, bool) for k in parts[0][1]}
    for f, (te, c, _) in enumerate(parts):
        fold[te] = f
        for k in c:
            cue[k][te] = c[k]
    np.savez_compressed(os.path.join(WORK, "oof_defog.npz"), fold=fold, **cue)
    with open(os.path.join(WORK, "chosen_configs.json"), "w") as fh:
        json.dump({k: [p[2][k] for p in parts] for k in cue}, fh, default=float)
    print("ladder done")


def load():
    from s24_reproduce_d3 import dev_pool
    z = np.load(os.path.join(WORK, "oof_defog.npz"))
    return dev_pool("defog"), z, json.load(open(os.path.join(WORK, "chosen_configs.json")))


def against_chance(name, cue, pool, n):
    r = K.evaluate(pool, cue)
    c, t = K.surrogate(pool, cue, n, C.SEED)
    return dict(detector=name, episodes=r["episodes"], coverage=r["coverage_%"], coverage_chance=c.mean(),
                p_coverage=(1 + (c >= r["coverage_%"]).sum()) / (n + 1.0), timely=r["timely_%"], timely_chance=t.mean(),
                p_timely=(1 + (t >= r["timely_%"]).sum()) / (n + 1.0), fa_per_h=r["fa_per_h"],
                false_cue_time=r["false_on_%"], hours=r["hours"])


def report():
    from s5_report import episode_labels, task_group
    from s10_posthoc import per_subject, boot_diff
    from s24_reproduce_d3 import offsets, observed_fraction, shifted_fraction, test_vs_chance
    pool, z, chosen = load()
    names = [k for k in z.files if k != "fold"]
    save(Parallel(JOBS)(delayed(against_chance)(k, z[k], pool, C.N_SHIFTS) for k in names), "development.csv")
    code = {v: k for k, v in json.load(open(os.path.join(PREP, "task_codes.json"))).items()}
    group = np.array([task_group(code[t]) if t >= 0 else "none" for t in pool.task])
    rows = []
    for k in names:
        fa = K.evaluate(pool, z[k], detail=True)[3]
        for g in ("Rest", "Turning", "TUG", "Hotspot", "4MW", "MB"):
            m = group == g
            h = (m & pool.score).sum() * C.hop_s() / 3600
            rows.append(dict(detector=k, task=g, hours=h, false_alarms=int(m[fa].sum()), fa_per_h=m[fa].sum() / h,
                             false_cue_time=100 * z[k][m & pool.score & ~pool.target].mean()))
    save(rows, "false_alarms_by_task.csv")
    trigger, motor = episode_labels(pool, pd.read_csv(os.path.join(PREP, "events_fi.csv")))
    no_gate = np.zeros(len(pool.rec), bool)
    for f, cfg in enumerate(chosen[D3]):
        c = S.apply(pool, pool.F[:, 0], pool.F[:, 1], dict(cfg, g=None))
        no_gate[z["fold"] == f] = c[z["fold"] == f]
    off, rows = offsets(pool), []
    for name, cue in ((D3, z[D3]), ("D4_D3_plus_arrest", z["D4_D3_plus_arrest"]), ("D3 without gate", no_gate)):
        hit, shifted = observed_fraction(pool, cue) > 0, shifted_fraction(pool, cue, off) > 0
        for label, keep in (("kinetic", motor == "kinetic"), ("akinetic", motor == "akinetic"),
                            ("Turn", trigger == "Turn"), ("Walking", trigger == "Walking")):
            rows.append(dict(detector=name, episode_type=label, **test_vs_chance(hit, shifted, keep)))
    save(rows, "coverage_by_fog_type.csv")
    rng = np.random.RandomState(C.SEED)
    tab = {k: per_subject(pool, z[k])[0] for k in (D3, "D0_FI", "D5_LR_hyst")}
    rows = []
    for a, b in ((D3, "D0_FI"), ("D5_LR_hyst", D3)):
        lo, hi = boot_diff(tab[a], tab[b], rng)[:2]
        rows.append(dict(difference=a + " - " + b, coverage_points=K.evaluate(pool, z[a])["coverage_%"] - K.evaluate(pool, z[b])["coverage_%"], ci_low=lo, ci_high=hi))
    save(rows, "paired_differences.csv")


def offset():
    """s25_threshold_transfer.part_a2 for DeFOG"""
    import s25_threshold_transfer as X
    pool, z, chosen = load()
    X.dev_folds = lambda ds: {**{k + "__10": z[k] for k in z.files if k != "fold"}, "fold": z["fold"]}
    X.CHOSEN = {"defog": {k + "|10": v for k, v in chosen.items()}}
    X.save = lambda rows, name: save(rows, name.replace("s25_calibration", "threshold_offset"))
    source = open(os.path.join(HERE, "s25_threshold_transfer.py")).read()
    part = source[source.index("def part_a2"):source.index("if __name__")].replace('("tdcsfog", "defog", "daphnet")', '("defog",)')
    exec(compile(part, "s25_threshold_transfer.py", "exec"), X.__dict__)
    X.part_a2()


VARIANTS = {"main": (256, (3.0, 8.0)), "2 s window": (128, (3.0, 8.0)), "6 s window": (384, (3.0, 8.0)),
            "freeze band 3-10 Hz": (256, (3.0, 10.0)), "freeze band 3.5-8 Hz": (256, (3.5, 8.0))}


def variant_features(v):
    C.WIN_LONG, C.FRZ_BAND = VARIANTS[v]
    recs = pd.read_csv(os.path.join(PREP, "recordings.csv")).rec
    F = [K.hop_features(np.load(os.path.join(PREP, r + ".npz"))["acc"].astype(float))[0][:, :2] for r in recs]
    C.WIN_LONG, C.FRZ_BAND = VARIANTS["main"]
    return v, np.concatenate(F)


def variant_pool(F):
    from s24_reproduce_d3 import dev_pool
    C.PREP = PREP
    p = dev_pool("defog")
    return K.Pool(F, p.fog, p.score, p.ev, p.task, p.rec, p.subject)


def variant_fold(v, F, fold, f):
    p, te = variant_pool(F), fold == f
    a, b = p.subset(~te), p.subset(te)
    cfgs = S.configs_for("hyst", a.F[:, 0], a.F[:, 1], a.score)
    grid, out = S.run_grid(a, a.F[:, 0], a.F[:, 1], cfgs), {}
    for k in ([None, 1, 4, 8] if v == "main" else [None]):
        i = [j for j, c in enumerate(cfgs) if k is None or c["k"] == k]
        cfg = S.choose([grid[j] for j in i], [cfgs[j] for j in i], C.MAIN_BUDGET)
        out[v if k is None else "smoothing k=%d" % k] = S.apply(b, b.F[:, 0], b.F[:, 1], cfg)
    return te, out


def variant_score(name, F, cue):
    from s15_patient_latency import latencies
    p = variant_pool(F)
    r = against_chance(name, cue, p, 200)
    x = latencies(p, cue)
    x = x[np.isfinite(x) & (x > 0)]
    r.update(gain=r["coverage"] - r["coverage_chance"], median_latency_after_onset_s=np.median(x), cued_after_onset=len(x))
    return r


def variants():
    fold = np.load(os.path.join(WORK, "oof_defog.npz"))["fold"]
    F = dict(Parallel(JOBS)(delayed(variant_features)(v) for v in VARIANTS))
    cue = {}
    for te, out in Parallel(JOBS)(delayed(variant_fold)(v, F[v], fold, f) for v in VARIANTS for f in range(C.N_FOLDS)):
        for k, c in out.items():
            cue.setdefault(k, np.zeros(len(te), bool))[te] = c
    save(Parallel(JOBS)(delayed(variant_score)(k, F.get(k, F["main"]), c) for k, c in cue.items()), "variants.csv")


def gbt():
    """development part of s11_v2_develop.main; the other two development sets keep their labels"""
    import s11_v2_develop as X
    both = os.path.join(WORK, "prepared_all")
    src = os.path.join(DATA, "prepared_fi")
    os.makedirs(both, exist_ok=True)
    r = pd.read_csv(os.path.join(src, "recordings.csv"))
    r.to_csv(os.path.join(both, "recordings.csv"), index=False)
    for x in r.itertuples():
        shutil.copy(os.path.join(PREP if x.dataset == "defog" else src, x.rec + ".npz"), both)
    C.PREP = both
    source = open(os.path.join(HERE, "s11_v2_develop.py")).read()
    part = source[source.index("def main"):source.index('    print("\\nfreezing v2')]
    X.OUT2 = os.path.join(WORK, "v2")
    exec(compile(part, "s11_v2_develop.py", "exec"), X.__dict__)
    X.main()
    d = pd.read_csv(os.path.join(WORK, "v2", "v2_cv_summary.csv"))
    save(d[d.dataset == "defog"], "gbt.csv")


def cnn():
    """s4_cnn on DeFOG; repeated runs differ slightly because of non-deterministic operations"""
    import s4_cnn as X
    C.OUT = os.path.join(WORK, "cnn")
    os.makedirs(C.OUT, exist_ok=True)
    X.main(["defog"])
    q = np.load(os.path.join(C.OUT, "oof_cnn_defog.npz"))
    from s24_reproduce_d3 import dev_pool
    save([against_chance("D6_CNN_hyst", q["D6_CNN_hyst__10"], dev_pool("defog"), C.N_SHIFTS)], "cnn.csv")


if __name__ == "__main__":
    steps = dict(prepare=prepare, ladder=ladder, report=report, offset=offset, variants=variants, gbt=gbt, cnn=cnn)
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit(__doc__)
    steps[sys.argv[1]]()
