#!/usr/bin/env python3
"""Usage: find_sources.py FLAT.tsv v1 v2 ...   (v in percent as printed in the paper)
   Lists evidence leaves equal to v/100 (to 4+ decimals) or v. Candidate finder only."""
import sys
flat = sys.argv[1]; vals = sys.argv[2:]
rows = [l.rstrip('\n').split('\t') for l in open(flat)]
rows = [(f, p, float(v)) for f, p, v in rows]
for s in vals:
    d = len(s.split('.')[1]) if '.' in s else 0
    v = float(s); hits = []
    for f, p, x in rows:
        if abs(x * 100 - v) < 0.5 * 10 ** (-d) * 1.0001 and abs(round(x * 100, d) - v) < 1e-9: hits.append((f, p, x))
        elif abs(x - v) < 1e-9: hits.append((f, p, x))
    print(f'## {s} ({len(hits)})')
    for h in hits[:8]: print('   ', *h)
