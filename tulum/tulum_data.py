"""tulum_data.py - parsing, label resolution, usable-day rules and 1 Hz grid for CASAS Tulum.

CLI (read-only report):
    py tulum_data.py "C:\\path\\to\\new_labeled_data.zip" --test_start 2010-02-07
Writes tulum_prepare_report.json next to this script. Library functions are reused by the pipeline.

Design (every rule is reported by the CLI):
  * Events are parsed from tulum1.txt / tulum2.txt (date and time separated by a space or a tab).
  * Motion sensors M001..M031 carry ON/OFF; only values starting with ON or OFF are used (typos such as
    'ON4'/'OFF5'/'OF' are normalised; unreadable values such as 'O' and numeric values on M sensors are dropped).
    Temperature sensors T001..T005 are NOT used (they track the season and would act as a time proxy).
  * Labels are begin/end intervals. Resident-tagged labels are merged across residents
    (R1_Sleeping_in_Bed, R2_Sleeping_in_Bed -> Sleeping_in_Bed). 'begub' is read as 'begin'. A 'begin' while the same
    label instance is open closes the earlier one at that moment; an 'end' without an open 'begin' is ignored.
  * Overlaps: at every instant the class whose interval started most recently wins; no open interval -> class 'Other'.
  * A calendar day is USABLE if it lies in [first_day, last_day], has >= min_events events, a labelled share within
    [min_label, max_label], and no silent stretch (no event of any sensor) of >= max_silent_h hours inside the day.
  * Sample at integer second t = state of sensors / labels in effect at that instant. Features restart after any
    discontinuity (a missing day), so a run is a maximal block of consecutive usable days.
"""
import sys, os, re, json, zipfile
from collections import Counter, defaultdict
from datetime import date
import numpy as np

DAY = 86400
LINE = re.compile(r'^(\d{4})-(\d{2})-(\d{2})\s+(\d{2}):(\d{2}):(\d{2})(\.\d+)?\s+(\S+)\s+(\S+)(?:\s+(\S+))?(?:\s+(\S+))?')
_ord = {}

def _epoch(y, mo, d, h, mi, s, frac):
    o = _ord.get((y, mo, d))
    if o is None:
        o = _ord[(y, mo, d)] = date(y, mo, d).toordinal()
    return o * DAY + h * 3600 + mi * 60 + s + (float(frac) if frac else 0.0)

def iter_files(p):
    if os.path.isdir(p):
        for d, _, fs in os.walk(p):
            for f in sorted(fs):
                yield os.path.join(d, f), (lambda fp=os.path.join(d, f): open(fp, 'rb').read())
    elif p.lower().endswith('.zip'):
        z = zipfile.ZipFile(p)
        for n in sorted(z.namelist()):
            if not n.endswith('/'):
                yield n, (lambda n=n: z.read(n))
    else:
        yield p, (lambda: open(p, 'rb').read())

def parse_events(path):
    """-> dict with sorted arrays t, sensor (str), value (str), label (str), mark (str) and parse counters."""
    T, S, V, L, M = [], [], [], [], []
    for name, reader in iter_files(path):
        if 'tulum' not in name.lower():
            continue
        for line in reader().decode('utf-8', 'replace').splitlines():
            m = LINE.match(line.strip())
            if not m:
                continue
            y, mo, d, h, mi, s = (int(m.group(i)) for i in range(1, 7))
            T.append(_epoch(y, mo, d, h, mi, s, m.group(7))); S.append(m.group(8)); V.append(m.group(9))
            L.append(m.group(10) or ''); M.append((m.group(11) or '').lower())
    order = np.argsort(np.asarray(T), kind='stable')
    pick = lambda a: np.asarray(a, dtype=object)[order]
    return dict(t=np.asarray(T)[order], sensor=pick(S), value=pick(V), label=pick(L), mark=pick(M))

def norm_value(v):
    u = v.upper()
    if u.startswith('ON'): return 1
    if u.startswith('OFF') or u == 'OF': return 0
    return -1

def merged_class(label):
    return re.sub(r'^R\d+_', '', label)

def resolve_labels(ev, caps=None):
    """-> timeline arrays (times, class_ids), class names (0 = Other), diagnostics."""
    diag = Counter(); open_ = {}; ints = []
    lab = ev['label']; mk = ev['mark']; t = ev['t']
    for i in np.nonzero((lab != '') & (mk != ''))[0]:
        key = lab[i]
        if mk[i] in ('begin', 'begub'):
            if mk[i] == 'begub': diag['begub_read_as_begin'] += 1
            if key in open_:
                diag['begin_while_open_closed_earlier'] += 1
                ints.append((open_[key], t[i], key))
            open_[key] = t[i]
        elif mk[i] == 'end':
            if key in open_: ints.append((open_.pop(key), t[i], key))
            else: diag['orphan_end_ignored'] += 1
        else:
            diag['unknown_marker_' + mk[i]] += 1
    diag['unclosed_at_end'] = len(open_)
    classes = sorted({merged_class(k) for _, _, k in ints})
    if caps:   # caps = (max_len_h for non-sleep classes, max_len_h for Sleeping_in_Bed); longer intervals are label errors -> dropped (become 'Other')
        kept = []; dropped = Counter(); dropped_h = Counter()
        for b, e, k in ints:
            cap = (caps[1] if merged_class(k) == 'Sleeping_in_Bed' else caps[0]) * 3600
            if e - b > cap: dropped[merged_class(k)] += 1; dropped_h[merged_class(k)] += (e - b) / 3600
            else: kept.append((b, e, k))
        diag['cap_dropped_intervals'] = dict(dropped); diag['cap_dropped_hours'] = {c: round(float(v), 1) for c, v in dropped_h.items()}
        ints = kept
    cid = {c: i + 1 for i, c in enumerate(classes)}
    names = ['Other'] + classes
    bnd = []
    for b, e, k in ints:
        bnd.append((b, 1, cid[merged_class(k)])); bnd.append((e, 0, cid[merged_class(k)]))
    bnd.sort(key=lambda x: (x[0], x[1]))
    cnt = Counter(); start = {}; state = 0
    times, states = [], []
    combos = Counter(); tprev = None; lab_s = 0.0; ov_s = 0.0
    for tt, kind, c in bnd:
        act = tuple(sorted(k for k, v in cnt.items() if v > 0))
        if tprev is not None and act:
            lab_s += tt - tprev
            if len(act) >= 2:
                ov_s += tt - tprev; combos[tuple(names[k] for k in act)] += tt - tprev
        if kind: cnt[c] += 1; start[c] = tt
        else: cnt[c] -= 1
        act = [k for k, v in cnt.items() if v > 0]
        new = max(act, key=lambda k: start[k]) if act else 0
        if new != state or not times:
            times.append(tt); states.append(new); state = new
        tprev = tt
    diag['labelled_hours'] = round(float(lab_s) / 3600, 1); diag['overlap_share_of_labelled_time'] = round(float(ov_s) / max(lab_s, 1), 4)
    diag['top_overlap_combinations_hours'] = [[list(k), round(float(v) / 3600, 1)] for k, v in combos.most_common(12)]
    return np.asarray(times), np.asarray(states, dtype=np.int16), names, dict(diag), ints

def state_at(times, states, g):
    idx = np.searchsorted(times, g, side='right') - 1
    out = np.zeros(len(g), dtype=np.int16); ok = idx >= 0
    out[ok] = states[idx[ok]]; return out

def day_table(ev, tl_times, tl_states, p):
    """per calendar day statistics and the usable flag with reasons."""
    mt = ev['t']; days = {}
    do = (mt // DAY).astype(np.int64)
    for o in np.unique(do):
        days[int(o)] = dict(date=date.fromordinal(int(o)).isoformat(), events=int((do == o).sum()), silent_h=0.0, label_share=0.0)
    # longest silent stretch (no event of any sensor) overlapping each day
    gaps = np.nonzero(np.diff(mt) > 3600)[0]
    for i in gaps:
        a, b = mt[i], mt[i + 1]
        for o in range(int(a // DAY), int(b // DAY) + 1):
            if o in days:
                ov = (min(b, (o + 1) * DAY) - max(a, o * DAY)) / 3600.0
                days[o]['silent_h'] = max(days[o]['silent_h'], round(ov, 2))
    # labelled share = share of seconds whose state != Other (sampled on the 1 Hz grid)
    for o, d in days.items():
        g = o * DAY + np.arange(DAY, dtype=np.float64)
        d['label_share'] = round(float((state_at(tl_times, tl_states, g) != 0).mean()), 3)
    first = date.fromisoformat(p['first_day']).toordinal(); last = date.fromisoformat(p['last_day']).toordinal()
    for o, d in days.items():
        why = []
        if not (first <= o <= last): why.append('outside_period')
        if d['events'] < p['min_events']: why.append('few_events')
        if not (p['min_label'] <= d['label_share'] <= p['max_label']): why.append('label_share')
        if d['silent_h'] >= p['max_silent_h']: why.append('silent_stretch')
        d['usable'] = not why; d['reasons'] = why
    return days

def runs_of(days):
    ok = sorted(o for o, d in days.items() if d['usable']); out = []; s = pv = None
    for o in ok:
        if s is None: s = pv = o
        elif o == pv + 1: pv = o
        else: out.append((s, pv)); s = pv = o
    if s is not None: out.append((s, pv))
    return out

def build_grid(runs, tl_times, tl_states):
    """-> list of segments: dict(first_day, n_days, t0 (epoch of first second), label (int16 per second))"""
    segs = []
    for a, b in runs:
        g = a * DAY + np.arange((b - a + 1) * DAY, dtype=np.float64)
        segs.append(dict(first_day=a, n_days=b - a + 1, t0=a * DAY, label=state_at(tl_times, tl_states, g)))
    return segs

DEFAULTS = dict(first_day='2009-09-26', last_day='2010-03-12', min_events=2000, min_label=0.30, max_label=0.97, max_silent_h=12.0,
                max_len_h=6.0, max_sleep_h=14.0)

def prepare(path, p=None, test_start='2010-02-07'):
    """Shared by the report and the pipeline. Day usability is decided on the UNCAPPED label timeline (stuck-label days stay
    excluded); the 1 Hz label grids use the CAPPED timeline (stuck intervals leaking into neighbouring usable days are removed)."""
    p = dict(DEFAULTS if p is None else p)
    ev = parse_events(path)
    t_raw, s_raw, names, diag_raw, _ = resolve_labels(ev)
    days = day_table(ev, t_raw, s_raw, p); runs = runs_of(days)
    caps = (p['max_len_h'], p['max_sleep_h']) if p['max_len_h'] > 0 else None
    t_c, s_c, names_c, diag_c, _ = resolve_labels(ev, caps)
    assert names_c == names
    segs = build_grid(runs, t_c, s_c)
    return dict(ev=ev, names=names, days=days, runs=runs, segs=segs, diag=diag_c, diag_raw=diag_raw, params=p,
                test_start_ord=date.fromisoformat(test_start).toordinal())

def main():
    if len(sys.argv) < 2: sys.exit('usage: py tulum_data.py <zip|folder> [--test_start YYYY-MM-DD]')
    path = sys.argv[1]; p = dict(DEFAULTS)
    test_start = sys.argv[sys.argv.index('--test_start') + 1] if '--test_start' in sys.argv else '2010-02-07'
    for k in DEFAULTS:
        if '--' + k in sys.argv:
            v = sys.argv[sys.argv.index('--' + k) + 1]; p[k] = type(DEFAULTS[k])(v)
    P = prepare(path, p, test_start); ev = P['ev']
    rep = dict(params=p, test_start=test_start, n_events=int(len(ev['t'])))
    mot = np.array([s.startswith('M') for s in ev['sensor']]); val = np.array([norm_value(v) for v in ev['value']])
    rep['motion_events'] = int(mot.sum()); rep['motion_events_dropped_unreadable_value'] = int((mot & (val < 0)).sum())
    names = P['names']; diag = P['diag_raw']
    rep['label_diagnostics'] = diag; rep['classes'] = names; rep['cap_rule'] = {k: P['diag'].get(k) for k in ('cap_dropped_intervals', 'cap_dropped_hours')}
    days = P['days']; runs = P['runs']; rep['n_days_total'] = len(days); rep['n_days_usable'] = sum(d['usable'] for d in days.values())
    rep['runs'] = [dict(start=date.fromordinal(a).isoformat(), end=date.fromordinal(b).isoformat(), days=b - a + 1) for a, b in runs]
    rep['excluded_days_inside_period'] = {d['date']: d['reasons'] for o, d in sorted(days.items()) if not d['usable'] and 'outside_period' not in d['reasons']}
    rep['n_excluded_before_or_after_period'] = sum('outside_period' in d['reasons'] for d in days.values())
    segs = P['segs']; ts_o = date.fromisoformat(test_start).toordinal()
    K = len(names); tr_cnt = np.zeros(K, np.int64); te_cnt = np.zeros(K, np.int64); tr_tr = Counter(); te_tr = Counter()
    n_tr = n_te = ch_tr = ch_te = 0; tr_days = te_days = 0
    nxt = np.zeros((K, K), np.int64); te_pairs = []
    for sg in segs:
        lab = sg['label'].astype(np.int64); day_idx = np.arange(len(lab)) // DAY + sg['first_day']
        is_te = day_idx >= ts_o
        for part, (cnt, trc) in ((False, (tr_cnt, tr_tr)), (True, (te_cnt, te_tr))):
            m = is_te == part
            if m.any(): cnt += np.bincount(lab[m], minlength=K)
        chg = np.nonzero(lab[1:] != lab[:-1])[0] + 1
        for i in chg:
            if is_te[i]: ch_te += 1; te_tr[(int(lab[i - 1]), int(lab[i]))] += 1
            else: ch_tr += 1; tr_tr[(int(lab[i - 1]), int(lab[i]))] += 1
        n_tr += int((~is_te).sum()); n_te += int(is_te.sum())
    rep['split'] = dict(train_seconds=n_tr, test_seconds=n_te, train_days=n_tr // DAY, test_days=n_te // DAY,
                        train_transitions=ch_tr, test_transitions=ch_te,
                        persistence_accuracy_test=round(1 - ch_te / max(n_te, 1), 6), persistence_accuracy_train=round(1 - ch_tr / max(n_tr, 1), 6),
                        transitions_per_test_day=round(ch_te / max(n_te // DAY, 1), 1))
    rep['class_seconds'] = {names[i]: dict(train=int(tr_cnt[i]), test=int(te_cnt[i])) for i in range(K)}
    rep['classes_unseen_in_train_but_in_test'] = {names[i]: int(te_cnt[i]) for i in range(K) if tr_cnt[i] == 0 and te_cnt[i] > 0}
    rep['test_transitions_into_unseen_class'] = int(sum(v for (a, b), v in te_tr.items() if tr_cnt[b] == 0))
    rep['top_test_transition_pairs'] = [[names[a], names[b], v] for (a, b), v in te_tr.most_common(10)]
    rep['share_of_test_transitions_into_Other_or_out_of_Other'] = round(sum(v for (a, b), v in te_tr.items() if a == 0 or b == 0) / max(ch_te, 1), 3)
    rep['days'] = [dict(d) for _, d in sorted(days.items())]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tulum_prepare_report.json')
    json.dump(rep, open(out, 'w'), indent=1, default=int)
    print('events', rep['n_events'], '| motion events', rep['motion_events'], '| unreadable motion values dropped', rep['motion_events_dropped_unreadable_value'])
    print('classes', len(names), '|', 'label diagnostics:', {k: v for k, v in diag.items() if k != 'top_overlap_combinations_hours'})
    print('cap rule (intervals dropped):', rep['cap_rule']); print('overlap combos (hours):', diag['top_overlap_combinations_hours'][:6])
    print('days total', rep['n_days_total'], '| usable', rep['n_days_usable'], '| excluded before/after period', rep['n_excluded_before_or_after_period'])
    print('runs:', rep['runs']); print('excluded inside period:', rep['excluded_days_inside_period'])
    print('split:', rep['split']); print('unseen classes in test:', rep['classes_unseen_in_train_but_in_test'], '| test transitions into unseen:', rep['test_transitions_into_unseen_class'])
    print('share of test transitions touching Other:', rep['share_of_test_transitions_into_Other_or_out_of_Other'])
    print('top test transition pairs:', rep['top_test_transition_pairs'][:5]); print('written', out)

if __name__ == '__main__':
    main()
