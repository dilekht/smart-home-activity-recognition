"""inspect_casas.py - read-only inspector for a downloaded CASAS-style dataset.

Usage (Windows):   py inspect_casas.py "C:\\path\\to\\labeled_data.zip" tulum
                   (folder, file or .zip; the optional 2nd argument keeps only files whose name contains it;
                   use  --list  as the 2nd argument to just print the file names)
Writes casas_inspect.json next to this script and prints a short report.
It does not modify any data and needs only the Python standard library.
"""
import sys, os, re, json, zipfile, io
from collections import Counter, defaultdict
from datetime import datetime

if len(sys.argv) < 2:
    sys.exit("usage: py inspect_casas.py <folder|file|zip>")
root = sys.argv[1]
FILTER = sys.argv[2].lower() if len(sys.argv) > 2 else None

def iter_files(p):
    if os.path.isdir(p):
        for d, _, fs in os.walk(p):
            for f in sorted(fs):
                yield os.path.join(d, f), (lambda fp=os.path.join(d, f): open(fp, "rb").read())
    elif p.lower().endswith(".zip"):
        z = zipfile.ZipFile(p)
        for n in sorted(z.namelist()):
            if not n.endswith("/"):
                yield n, (lambda n=n: z.read(n))
    else:
        yield p, (lambda: open(p, "rb").read())

if FILTER == "--list":
    for n, _ in iter_files(root): print(n)
    sys.exit(0)

DT = re.compile(r"^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2}(?:\.\d+)?)")
rep = {"files": [], "notes": [], "filter": FILTER}
sensors = Counter(); values = Counter(); labels = Counter(); lab_marks = defaultdict(Counter)
days = Counter(); first = last = None; bad = 0; total = 0; gaps = []
samples_plain, samples_labeled = [], []
prev_ts = None; ncols = Counter()

for name, reader in iter_files(root):
    if FILTER and FILTER not in name.lower():
        continue
    raw = reader()
    if b"\x00" in raw[:2000]:
        rep["files"].append({"name": name, "kind": "binary/skipped", "bytes": len(raw)}); continue
    text = raw.decode("utf-8", "replace")
    lines = text.splitlines(); n_ok = n_bad = 0
    fi = {"name": name, "bytes": len(raw), "lines": len(lines), "head": [l[:140] for l in lines[:5]]}
    for l in lines:
        m = DT.match(l.strip())
        if not m:
            if l.strip(): n_bad += 1
            continue
        n_ok += 1; total += 1
        toks = l.strip().replace("\t", " ").split()
        ncols[len(toks)] += 1
        d, t = m.group(1), m.group(2)
        days[d] += 1
        ts = datetime.strptime(d + " " + t.split(".")[0], "%Y-%m-%d %H:%M:%S")
        if first is None or ts < first: first = ts
        if last is None or ts > last: last = ts
        if prev_ts is not None:
            gap = (ts - prev_ts).total_seconds()
            if gap > 3600: gaps.append((str(prev_ts), str(ts), gap))
        prev_ts = ts
        # tokens after date and time: sensor, value, [label ...]
        rest = toks[1:] if m.group(0)[10] == "T" else toks[2:]
        if len(rest) >= 1: sensors[rest[0]] += 1
        if len(rest) >= 2: values[rest[1]] += 1
        if len(rest) >= 3:
            lab = rest[2]; mark = rest[3] if len(rest) >= 4 else ""
            labels[lab] += 1; lab_marks[lab][mark] += 1
            if len(samples_labeled) < 12: samples_labeled.append(l.strip()[:160])
        elif len(samples_plain) < 6:
            samples_plain.append(l.strip()[:160])
    fi.update(parsed=n_ok, unparsed=n_bad); bad += n_bad
    rep["files"].append(fi)

rep["total_events"] = total; rep["unparsed_nonblank_lines"] = bad
rep["first"] = str(first); rep["last"] = str(last)
rep["n_calendar_days_with_events"] = len(days)
rep["span_days"] = ((last - first).days + 1) if first else 0
rep["events_per_day"] = {"min": min(days.values()) if days else 0, "max": max(days.values()) if days else 0}
rep["tokens_per_line"] = dict(ncols)
rep["sensor_prefixes"] = dict(Counter(re.match(r"[A-Za-z]+", s).group(0) if re.match(r"[A-Za-z]+", s) else s for s in sensors.elements()))
rep["n_sensors"] = len(sensors); rep["sensors_top"] = sensors.most_common(15)
rep["values_top"] = values.most_common(12)
rep["labels"] = {k: dict(lab_marks[k]) for k in sorted(labels)}
rep["n_label_tokens"] = len(labels)
rep["resident_prefixes"] = dict(Counter(re.match(r"R\d+", k).group(0) for k in labels if re.match(r"R\d+", k)))
rep["gaps_over_1h"] = {"count": len(gaps), "longest": sorted(gaps, key=lambda x: -x[2])[:5]}
rep["sample_unlabeled"] = samples_plain; rep["sample_labeled"] = samples_labeled
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "casas_inspect.json")
json.dump(rep, open(out, "w", encoding="utf-8"), indent=1)

print(f"files: {len(rep['files'])} | events: {total} | unparsed lines: {bad}")
print(f"span: {rep['first']}  ->  {rep['last']}  ({rep['span_days']} days, {len(days)} days with events)")
print("tokens per line:", dict(ncols))
print("sensors:", len(sensors), "| prefixes:", rep["sensor_prefixes"])
print("values:", values.most_common(8))
print(f"label tokens: {len(labels)} | resident prefixes: {rep['resident_prefixes']}")
for k in sorted(labels)[:60]: print("   ", k, dict(lab_marks[k]))
print("gaps > 1h:", len(gaps))
print("sample labeled lines:"); [print("   ", s) for s in samples_labeled[:6]]
print("\nFull report written to", out)
