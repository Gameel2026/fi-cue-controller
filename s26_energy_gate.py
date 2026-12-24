"""Post hoc check (no frozen setting is changed).

D3 with its published energy gate, without the gate and with a sweep of gate values, all other settings unchanged.
Development: patient-grouped cross-validation settings, by kinetic and akinetic episodes, false alarms also in DeFOG rest.
Test sets: frozen settings, overall. The thresholds are not selected again, so the false-alarm rate moves with the gate.
Outputs: s26_gate_dev.csv, s26_gate_test.csv, s26_gate_silenced_dev.csv
"""
import os
import json
import numpy as np
import pandas as pd
import fi_config as C
import fi_core as K
import fi_select as S
from s5_report import episode_labels, task_group
from s24_reproduce_d3 import (SETS, D3, CHOSEN, FROZEN, MAIN, test_pool, dev_pool, dev_folds, frozen_cue, offsets,
                              observed_fraction, shifted_fraction, test_vs_chance, save)

GATES = [("published", "published"), ("no gate", None)] + [("%.1f" % g, g) for g in (1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)]


def with_gate(cfg, g):
    return cfg if g == "published" else dict(cfg, g=g)


def main():
    events = pd.read_csv(os.path.join(C.PREP, "events_fi.csv"))
    code = {v: k for k, v in json.load(open(os.path.join(C.PREP, "task_codes.json"))).items()}
    rows, lost = [], []
    for ds in ("tdcsfog", "defog", "daphnet"):
        pool, z = dev_pool(ds), dev_folds(ds)
        off = offsets(pool)
        _, kin = episode_labels(pool, events)
        rest = np.array([t >= 0 and task_group(code[t]) == "Rest" for t in pool.task])
        rest_h = (rest & pool.score).sum() * C.hop_s() / 3600
        hits = {}
        for label, g in GATES:
            cue = np.zeros(len(pool.rec), bool)
            for f, cfg in enumerate(CHOSEN[ds][D3 + "|10"]):
                c = S.apply(pool, pool.F[:, 0], pool.F[:, 1], with_gate(cfg, g))
                cue[z["fold"] == f] = c[z["fold"] == f]
            if g == "published":
                assert (cue == z[D3 + "__10"]).all()
            r, _, _, fa = K.evaluate(pool, cue, detail=True)
            hit, ch = observed_fraction(pool, cue) > 0, shifted_fraction(pool, cue, off) > 0
            hits[label] = hit
            groups = [("all", np.ones(len(hit), bool))]
            if ds != "daphnet":
                groups += [(k, kin == k) for k in ("kinetic", "akinetic")]
            for k, m in groups:
                rows.append(dict(dataset=ds, gate=label, episodes_type=k, **test_vs_chance(hit, ch, m), fa_per_h=r["fa_per_h"],
                                 false_cue=r["false_on_%"], rest_fa_per_h=rest[fa].sum() / rest_h if rest_h else np.nan,
                                 rest_false_cue=100 * cue[rest & pool.score & ~pool.target].mean() if rest_h else np.nan))
        for k in ("kinetic", "akinetic"):
            m = kin == k
            if m.any():
                a, b = hits["published"][m], hits["no gate"][m]
                lost.append(dict(dataset=ds, episodes_type=k, episodes=int(m.sum()), covered_with_gate=int(a.sum()),
                                 covered_without_gate=int(b.sum()), only_without_gate=int((b & ~a).sum()), only_with_gate=int((a & ~b).sum()),
                                 missed_both=int((~a & ~b).sum())))
        print(ds, "done", flush=True)
    save(rows, "s26_gate_dev.csv")
    save(lost, "s26_gate_silenced_dev.csv")
    rows = []
    for folder, ds, ctx in SETS:
        pool = test_pool(folder, ds)
        off = offsets(pool)
        for label, g in GATES:
            cue = frozen_cue(pool, ctx, D3, with_gate(FROZEN[ctx][D3][MAIN], g))
            r = K.evaluate(pool, cue)
            rows.append(dict(dataset=ds, gate=label, **test_vs_chance(observed_fraction(pool, cue) > 0, shifted_fraction(pool, cue, off) > 0),
                             fa_per_h=r["fa_per_h"], false_cue=r["false_on_%"], timely=r["timely_%"]))
    save(rows, "s26_gate_test.csv")


if __name__ == "__main__":
    main()
