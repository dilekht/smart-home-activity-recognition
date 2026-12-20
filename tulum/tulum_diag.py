"""tulum_diag.py - read-only diagnostic: label interval durations and sensitivity to the overlap rule.
    py tulum_diag.py "C:\\path\\to\\new_labeled_data.zip" --test_start 2010-02-07
Writes tulum_diag.json next to this script. Needs tulum_data.py in the same folder.
"""
import sys, os, json
from collections import defaultdict
from datetime import date
import numpy as np
import tulum_data as T

def timeline(ints, prio):
    names = ['Other'] + sorted({T.merged_class(k) for _, _, k in ints}); cid = {c: i for i, c in enumerate(names)}
    bnd = []
    for j, (b, e, k) in enumerate(ints):
        bnd.append((b, 1, j)); bnd.append((e, 0, j))
    bnd.sort(key=lambda x: (x[0], x[1]))
    openi = {}; times = []; states = []; cur = None
    for t, kind, j in bnd:
        if kind: openi[j] = prio(ints[j])
        else: openi.pop(j, None)
        new = cid[T.merged_class(ints[max(openi, key=openi.get)][2])] if openi else 0
        if new != cur: times.append(t); states.append(new); cur = new
    return np.asarray(times), np.asarray(states, dtype=np.int16), names

def main():
    path = sys.argv[1]
    test_start = sys.argv[sys.argv.index('--test_start') + 1] if '--test_start' in sys.argv else '2010-02-07'
    ev = T.parse_events(path)
    tl_t, tl_s, names, diag, ints = T.resolve_labels(ev)
    rep = {}
    by = defaultdict(list)
    for b, e, k in ints: by[T.merged_class(k)].append((e - b, b, k))
    rep['per_class_duration'] = {}
    for c, v in sorted(by.items()):
        d = np.array([x[0] for x in v]); top = sorted(v, reverse=True)[:4]
        rep['per_class_duration'][c] = dict(n=len(v), median_s=float(np.median(d)), p90_s=float(np.percentile(d, 90)), max_h=round(float(d.max()) / 3600, 2),
                                            n_over_3h=int((d > 10800).sum()), hours_in_intervals_over_3h=round(float(d[d > 10800].sum()) / 3600, 1),
                                            longest=[[round(x[0] / 3600, 2), date.fromordinal(int(x[1] // 86400)).isoformat(), x[2]] for x in top])
    days = T.day_table(ev, tl_t, tl_s, T.DEFAULTS); runs = T.runs_of(days); ts_o = date.fromisoformat(test_start).toordinal()
    rules = {'latest_start_wins': lambda i: i[0], 'shortest_interval_wins': lambda i: -(i[1] - i[0])}
    grids = {}; rep['rules'] = {}
    for rn, pr in rules.items():
        tt, ss, nm = timeline(ints, pr)
        segs = T.build_grid(runs, tt, ss); grids[rn] = segs
        K = len(nm); tr = np.zeros(K, np.int64); te = np.zeros(K, np.int64); ch = 0; n = 0
        for sg in segs:
            lab = sg['label'].astype(np.int64); isT = (np.arange(len(lab)) // T.DAY + sg['first_day']) >= ts_o
            tr += np.bincount(lab[~isT], minlength=K); te += np.bincount(lab[isT], minlength=K)
            chg = np.nonzero(lab[1:] != lab[:-1])[0] + 1; ch += int(isT[chg].sum()); n += int(isT.sum())
        rep['rules'][rn] = dict(test_persistence=round(1 - ch / n, 6), test_transitions=ch,
                                test_seconds={nm[i]: int(te[i]) for i in range(K) if te[i]}, train_seconds={nm[i]: int(tr[i]) for i in range(K) if tr[i]})
    agree = tot = 0
    for a, b in zip(grids['latest_start_wins'], grids['shortest_interval_wins']):
        agree += int((a['label'] == b['label']).sum()); tot += len(a['label'])
    rep['rule_agreement_share_of_usable_seconds'] = round(agree / tot, 4)
    json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tulum_diag.json'), 'w'), indent=1)
    print('agreement of the two overlap rules on usable seconds:', rep['rule_agreement_share_of_usable_seconds'])
    for c, v in rep['per_class_duration'].items():
        print(f"{c:22s} n={v['n']:5d} median={v['median_s']:8.0f}s p90={v['p90_s']:8.0f}s max={v['max_h']:6.2f}h  >3h: {v['n_over_3h']} ({v['hours_in_intervals_over_3h']} h)  longest: {v['longest'][:2]}")
    for rn, r in rep['rules'].items():
        print(rn, 'persistence', r['test_persistence'], 'transitions', r['test_transitions'], '| Enter_Home test s:', r['test_seconds'].get('Enter_Home', 0), '| Sleeping test s:', r['test_seconds'].get('Sleeping_in_Bed', 0))

if __name__ == '__main__':
    main()
