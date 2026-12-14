#!/usr/bin/env python3
"""Extract every numeric token from the paper .tex files (skipping \\cite/\\ref/\\label/\\includegraphics
   arguments and comments). Output: TSV file<TAB>line<TAB>value<TAB>context."""
import re, sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
FILES = ['subgeo_mtl_paper.tex','section1_2_intro_related.tex','section3_method.tex',
         'section4_experiments.tex','section5_discussion.tex','section6_appendix.tex']
STRIP = re.compile(r'\\(cite|ref|eqref|label|includegraphics|input|url|texttt|bibliographystyle|bibliography|author|ead|corref|cortext|journal)\*?(\[[^\]]*\])?\{[^}]*\}')
NUM = re.compile(r'(?<![A-Za-z\\_])[+-]?\d[\d,{}]*(?:\.\d+)?')
def clean(v):
    return v.replace('{,}', '').replace(',', '').replace('{', '').replace('}', '')
def main(out):
    rows = []
    for f in FILES:
        for i, line in enumerate(open(os.path.join(ROOT, 'docs', f)), 1):
            raw = line.rstrip('\n')
            s = re.split(r'(?<!\\)%', raw)[0]
            s2 = STRIP.sub(' ', s)
            if s2.strip().startswith(('\\usepackage', '\\documentclass', '\\setlength', '\\renewcommand', '\\newcommand', '\\affiliation')): continue
            for m in NUM.finditer(s2):
                v = clean(m.group(0))
                if not re.match(r'^[+-]?\d+(\.\d+)?$', v): continue
                a = max(0, m.start() - 40); b = min(len(s2), m.end() + 30)
                rows.append((f, i, v, s2[a:b].strip().replace('\t', ' ')))
    with open(out, 'w') as o:
        for r in rows: o.write('\t'.join(map(str, r)) + '\n')
    print(len(rows), 'numeric tokens ->', out)
if __name__ == '__main__': main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'docs/provenance/paper_tokens.tsv'))
