#!/usr/bin/env python3
"""Flatten every evidence JSON/CSV(/JSONL last rows) under runs/ and manifests/ into
   TSV rows: file<TAB>key_path<TAB>value  (numeric leaves only). Used by find_sources.py."""
import json, csv, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'docs/provenance/flat_index.tsv')
SKIP = ('_pylibs', 'node_modules', '.worktree', 'hyp_search', 'dirscan', 'triloop', 'encoder_study', 'topokernel',
        'unipercepnet_l', 'hscm', 'debug_f2', 'twinmixing_bdd100k_base', 'umobilevit', 'quantlane', 'S1_queue')
ONLY_PREFIX = ('runs/',)   # manifests are handled separately (counts only)
def walk(x, p, f, out):
    if isinstance(x, dict):
        for k, v in x.items(): walk(v, f'{p}/{k}', f, out)
    elif isinstance(x, list):
        for i, v in enumerate(x[:400]): walk(v, f'{p}[{i}]', f, out)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        out.append((f, p, x))
rows = []
for base in ('runs',):
    for dp, dn, fn in os.walk(os.path.join(ROOT, base)):
        if any(s in dp for s in SKIP): continue
        for n in fn:
            fp = os.path.join(dp, n); rel = os.path.relpath(fp, ROOT)
            try:
                if os.path.getsize(fp) > 30e6: continue
                if n.endswith('.json'):
                    walk(json.load(open(fp)), '', rel, rows)
                elif n.endswith('.jsonl'):
                    for i, l in enumerate(open(fp)):
                        l = l.strip()
                        if l: walk(json.loads(l), f'[{i}]', rel, rows)
                elif n.endswith('.csv'):
                    for i, r in enumerate(csv.DictReader(open(fp))):
                        for k, v in r.items():
                            try: rows.append((rel, f'[{i}:{r.get("name") or r.get("sample_id","")}]/{k}', float(v)))
                            except (ValueError, TypeError): pass
            except Exception as e:
                pass
with open(OUT, 'w') as o:
    for f, p, v in rows: o.write(f'{f}\t{p}\t{v}\n')
print(len(rows), 'numeric leaves ->', OUT)
