"""tulum_profile.py - read-only profiler for the labelled CASAS Tulum files.

Usage (Windows):  py tulum_profile.py "C:\\path\\to\\new_labeled_data.zip"
                  (a folder or the two files tulum1.txt / tulum2.txt also work)
Writes tulum_profile.json next to this script and prints a short report.
Standard library only; nothing is modified. Handles lines whose date and time are
separated by a space OR a tab, and the label markers begin / end (the typo 'begub' is
counted separately and treated as 'begin').
"""
import sys, os, re, json, zipfile, bisect
from collections import Counter, defaultdict
from datetime import date

if len(sys.argv) < 2:
    sys.exit('usage: py tulum_profile.py <zip|folder|file>')
root = sys.argv[1]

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

LINE = re.compile(r'^(\d{4})-(\d{2})-(\d{2})\s+(\d{2}):(\d{2}):(\d{2})(\.\d+)?\s+(\S+)\s+(\S+)(?:\s+(\S+))?(?:\s+(\S+))?')
ord_cache = {}
def to_epoch(y, mo, d, h, mi, s, frac):
    key = (y, mo, d)
    o = ord_cache.get(key)
    if o is None:
        o = ord_cache[key] = date(y, mo, d).toordinal()
    return o * 86400 + h * 3600 + mi * 60 + s + (float(frac) if frac else 0.0)

events = []                       # (t, sensor, value, label, mark)
n_lines = n_bad = n_unsorted = n_dup = 0
per_file = []
for name, reader in iter_files(root):
    if 'tulum' not in name.lower():
        continue
    raw = reader().decode('utf-8', 'replace')
    prev = None; nl = nb = 0
    for line in raw.splitlines():
        if not line.strip():
            continue
        nl += 1
        m = LINE.match(line.strip())
        if not m:
            nb += 1; continue
        y, mo, d, h, mi, s = (int(m.group(i)) for i in range(1, 7))
        t = to_epoch(y, mo, d, h, mi, s, m.group(7))
        if prev is not None and t < prev: n_unsorted += 1
        prev = t
        events.append((t, m.group(8), m.group(9), m.group(10), (m.group(11) or '').lower()))
    per_file.append({'name': name, 'lines': nl, 'unparsed': nb}); n_lines += nl; n_bad += nb

events.sort(key=lambda e: e[0])
rep = {'files': per_file, 'events': len(events), 'unparsed_lines': n_bad, 'out_of_order_lines_in_file_order': n_unsorted}
if not events:
    sys.exit('no events parsed - is this the Tulum data?')

def day_of(t): return int(t // 86400)           # ordinal of the calendar day
def day_str(o): return date.fromordinal(o).isoformat()

# ---- sensors
sens = Counter(); sval = defaultdict(Counter)
for t, s, v, l, mk in events:
    sens[s] += 1
    if len(sval[s]) < 40: sval[s][v] += 1
motion = sorted(s for s in sens if s.startswith('M')); other = sorted(s for s in sens if not s.startswith('M'))
rep['sensors'] = {'n': len(sens), 'motion': motion, 'other': other,
                  'other_value_examples': {s: list(sval[s].items())[:6] for s in other},
                  'motion_values': dict(Counter(v for t, s, v, l, mk in events if s.startswith('M')))}
dup = Counter((round(e[0], 3), e[1]) for e in events)
rep['duplicate_timestamp_sensor_pairs'] = sum(1 for c in dup.values() if c > 1)

# ---- per-day event coverage
by_day = defaultdict(list)
for e in events: by_day[day_of(e[0])].append(e[0])
days = {}
for o, ts in by_day.items():
    hours = len({int((t - o * 86400) // 3600) for t in ts})
    days[o] = {'date': day_str(o), 'events': len(ts), 'hours_with_events': hours,
               'first': round((min(ts) - o * 86400) / 3600, 2), 'last': round((max(ts) - o * 86400) / 3600, 2)}

# ---- label intervals
BEGIN = ('begin', 'begub'); intervals = []; open_ = {}
c = Counter()
for t, s, v, lab, mk in events:
    if not lab or not mk: continue
    if mk == 'begub': c['typo_begub'] += 1
    if mk in BEGIN:
        if lab in open_: c['begin_while_open'] += 1
        open_[lab] = t
    elif mk == 'end':
        if lab in open_:
            intervals.append((open_.pop(lab), t, lab))
        else:
            c['orphan_end'] += 1
    else:
        c['other_marker:' + mk] += 1
c['unclosed_at_end'] = len(open_)
rep['label_parsing'] = dict(c)
rep['n_intervals'] = len(intervals)
dur = sorted(e - b for b, e, l in intervals)
q = lambda p: dur[min(len(dur) - 1, int(p * len(dur)))] if dur else None
rep['interval_duration_s'] = {'min': dur[0] if dur else None, 'p10': q(.1), 'median': q(.5), 'p90': q(.9), 'max': dur[-1] if dur else None,
                              'n_under_10s': sum(1 for d in dur if d < 10), 'n_over_6h': sum(1 for d in dur if d > 21600)}
per_label = defaultdict(lambda: [0, 0.0])
for b, e, l in intervals: per_label[l][0] += 1; per_label[l][1] += e - b
rep['labels'] = {l: {'intervals': n, 'hours': round(s / 3600, 1), 'resident_tagged': bool(re.match(r'R\d+_', l))} for l, (n, s) in sorted(per_label.items())}

# ---- sweep: overlap, coverage, state changes (state = most recently started open interval, else Other)
bnds = []
for b, e, l in intervals: bnds.append((b, 1, l, b)); bnds.append((e, 0, l, b))
bnds.sort(key=lambda x: (x[0], x[1]))      # ends before begins at equal times
open_set = {}; state = 'Other'; changes = 0; lab_s = 0.0; ov_s = 0.0; tprev = None
cov = defaultdict(float); runs_state = Counter()
def add_cov(t0, t1):
    while t0 < t1:
        o = day_of(t0); nxt = min(t1, (o + 1) * 86400)
        cov[o] += nxt - t0; t0 = nxt
for t, kind, l, b in bnds:
    if tprev is not None and open_set:
        lab_s += t - tprev
        if len(open_set) >= 2: ov_s += t - tprev
        add_cov(tprev, t)
    if kind: open_set[(l, b)] = b
    else: open_set.pop((l, b), None)
    new = max(open_set, key=lambda k: open_set[k])[0] if open_set else 'Other'
    if new != state: changes += 1; runs_state[new] += 1
    state = new; tprev = t
rep['labelled_hours'] = round(lab_s / 3600, 1)
rep['overlap_share_of_labelled_time'] = round(ov_s / lab_s, 4) if lab_s else None
rep['state_changes_total'] = changes
rep['state_changes_into'] = dict(runs_state.most_common(30))
for o in days: days[o]['labelled_share'] = round(cov.get(o, 0.0) / 86400, 3)

# ---- runs of consecutive days
def runs(minhours):
    ok = sorted(o for o, d in days.items() if d['hours_with_events'] >= minhours)
    out = []; s = p = None
    for o in ok:
        if s is None: s = p = o
        elif o == p + 1: p = o
        else: out.append((s, p)); s = p = o
    if s is not None: out.append((s, p))
    return [{'start': day_str(a), 'end': day_str(b), 'days': b - a + 1} for a, b in out]
rep['runs_any_event'] = sorted(runs(1), key=lambda r: -r['days'])[:12]
rep['runs_ge12h_events'] = sorted(runs(12), key=lambda r: -r['days'])[:12]
rep['n_days_any'] = len(days); rep['n_days_ge12h'] = sum(1 for d in days.values() if d['hours_with_events'] >= 12)
rep['n_days_with_labels'] = sum(1 for d in days.values() if d['labelled_share'] > 0)
rep['n_days_labelled_ge50pct'] = sum(1 for d in days.values() if d['labelled_share'] >= 0.5)
rep['per_day'] = [days[o] for o in sorted(days)]
json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tulum_profile.json'), 'w'), indent=1)

print(f"events: {rep['events']} | unparsed: {n_bad} | out-of-order lines: {n_unsorted} | duplicate (time,sensor): {rep['duplicate_timestamp_sensor_pairs']}")
print(f"sensors: {len(motion)} motion + {len(other)} other {other}")
print(f"days with any event: {rep['n_days_any']} | >=12 h with events: {rep['n_days_ge12h']} | with labels: {rep['n_days_with_labels']} | >=50% labelled: {rep['n_days_labelled_ge50pct']}")
print('label parsing:', rep['label_parsing'])
print(f"intervals: {len(intervals)} | duration s: {rep['interval_duration_s']}")
print(f"labelled hours: {rep['labelled_hours']} | overlap share of labelled time: {rep['overlap_share_of_labelled_time']} | state changes: {changes}")
print('longest runs of consecutive days (>=12 h of events):')
for r in rep['runs_ge12h_events'][:6]: print('  ', r)
print('longest runs of consecutive days (any event):')
for r in rep['runs_any_event'][:6]: print('  ', r)
print('\nWritten: tulum_profile.json')
