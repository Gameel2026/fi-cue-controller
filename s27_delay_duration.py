"""Post hoc check (no frozen setting is changed). D3, frozen, five test sets.

C1) Covered episodes split by the state of the cue at onset. Latency, duration and remaining freezing time are measured on the
    SAME episodes. Definition 'leadin' is the published one (first cue sample in the episode or its 4-s lead-in);
    definition 'state' asks whether the cue is on at the onset sample itself.
C2) Coverage and circular-shift chance by episode duration, with the share of episodes and of freezing time.
C3) Coverage ceiling: share of episodes that are longer than the median post-onset latency.
Outputs: s27_onset_split.csv, s27_duration_bins.csv, s27_freezing_time.csv
"""
import numpy as np
import fi_config as C
from s15_patient_latency import latencies
from s24_reproduce_d3 import (SETS, D3, test_pool, frozen_cue, offsets, observed_fraction, shifted_fraction, test_vs_chance,
                              durations, save)

BINS = [("<1", 0, 1), ("1-2", 1, 2), ("2-4", 2, 4), ("4-8", 4, 8), (">=8", 8, 1e9), (">=4", 4, 1e9), ("<2", 0, 2), ("all", 0, 1e9)]


def q(v):
    return dict(zip(("median", "q1", "q3"), np.percentile(v, [50, 25, 75]))) if len(v) else dict(median=np.nan, q1=np.nan, q3=np.nan)


def main():
    split, bins, tot = [], [], []
    hop = C.hop_s()
    for folder, ds, ctx in SETS:
        pool = test_pool(folder, ds)
        cue = frozen_cue(pool, ctx, D3)
        off = offsets(pool)
        frac, chf = observed_fraction(pool, cue), shifted_fraction(pool, cue, off)
        dur = durations(pool)
        cov = frac > 0
        lat = latencies(pool, cue)
        n = len(dur)
        first = np.array([(np.argmax(cue[a:b + 1]) * hop if cue[a:b + 1].any() else np.nan) for a, b in zip(pool.ep_start, pool.ep_end)])
        for name, on, after in [("leadin", cov & (lat <= 0), cov & (lat > 0)), ("state", cov & (first == 0), cov & (first > 0))]:
            for grp, m in [("on by onset", on), ("started after onset", after)]:
                left = dur[m] - first[m]
                L, U, R = q(first[m]), q(dur[m]), q(left)
                split.append(dict(dataset=ds, definition=name, group=grp, episodes=int(m.sum()), pct_of_covered=100 * m.sum() / cov.sum(),
                                  pct_of_all=100 * m.mean(), latency=L["median"], lat_q1=L["q1"], lat_q3=L["q3"], duration=U["median"],
                                  dur_q1=U["q1"], dur_q3=U["q3"], time_left=R["median"], left_q1=R["q1"], left_q3=R["q3"],
                                  median_share_left=100 * np.median(left / dur[m]) if m.any() else np.nan,
                                  pct_left_ge1s=100 * np.mean(left >= 1) if m.any() else np.nan,
                                  pct_left_ge2s=100 * np.mean(left >= 2) if m.any() else np.nan,
                                  left_total_share=100 * left.sum() / dur[m].sum() if m.any() else np.nan))
        post = cov & (lat > 0)
        med = np.median(first[post])
        w = dur / dur.sum()
        t_obs, t_ch = 100 * (frac * w).sum(), 100 * (chf * w).sum(1)
        tot.append(dict(dataset=ds, episodes=n, median_duration=np.median(dur), median_duration_covered=np.median(dur[cov]),
                        median_duration_missed=np.median(dur[~cov]), freezing_time_min=dur.sum() / 60, freezing_time_cued_pct=t_obs,
                        chance_time_cued_pct=t_ch.mean(), p_time=(1 + (t_ch >= t_obs - 1e-9).sum()) / (len(t_ch) + 1.0),
                        freezing_time_in_covered_pct=100 * dur[cov].sum() / dur.sum(), median_post_onset_latency=med,
                        pct_episodes_longer_than_latency=100 * np.mean(dur > med)))
        for lab, lo, hi in BINS:
            m = (dur >= lo) & (dur < hi)
            r = test_vs_chance(cov, chf > 0, m)
            ww = dur * m
            r.update(dataset=ds, duration_s=lab, pct_of_episodes=100 * m.mean(), pct_of_freezing_time=100 * dur[m].sum() / dur.sum(),
                     time_cued=100 * (frac * ww).sum() / max(ww.sum(), 1e-9), patients=len(np.unique(pool.subject[pool.ep_start[m]])))
            bins.append(r)
    import pandas as pd
    b = pd.DataFrame(bins)
    save(split, "s27_onset_split.csv")
    save(b[["dataset", "duration_s", "episodes", "patients", "pct_of_episodes", "pct_of_freezing_time", "covered", "coverage", "chance", "gain", "p", "time_cued"]],
         "s27_duration_bins.csv")
    save(tot, "s27_freezing_time.csv")


if __name__ == "__main__":
    main()
