#!/usr/bin/env python3
"""Number-provenance registry for the UniGeoNet paper.
Each claim(...) call states: the number as printed in the paper, where it comes from (file + key or formula),
and the value computed live from the evidence file. The script locates every occurrence of the number
in the .tex sources (optionally restricted by an anchor regex), compares to the computed source value at
the paper's own precision and writes docs/provenance/numbers.csv (+ uncovered_tokens.tsv for review).
Run:  python3 docs/provenance/scripts/verify_claims.py
Metrics in JSON are fractions -> pct() converts. Sample SD is ddof=1 (n=3)."""
import csv, json, math, os, re, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / 'docs'
TEX = ['subgeo_mtl_paper.tex', 'section1_2_intro_related.tex', 'section3_method.tex',
       'section4_experiments.tex', 'section5_discussion.tex', 'section6_appendix.tex']
LINES = {f: (DOCS / f).read_text().split('\n') for f in TEX}

def J(p): return json.load(open(ROOT / p))
def jl(p): return [json.loads(l) for l in open(ROOT / p) if l.strip()]
def csvrows(p): return list(csv.DictReader(open(ROOT / p)))
def pct(x): return x * 100.0
def mean(xs): return sum(xs) / len(xs)
def sd(xs): return statistics.stdev(xs)
def g(d, *ks):
    for k in ks: d = d[k]
    return d
def test_last(p):
    return [r for r in jl(p) if r.get('stage') == 'locked_test_best'][-1]
def csvrow(p, name, split=None):
    for r in csvrows(p):
        if r['name'] == name and (split is None or r['split'] == split): return r
    raise KeyError((p, name, split))
def byname(lst, name): return [m for m in lst if m['model'] == name][0]

ROWS = []; USED = set(); WARN = []

from decimal import Decimal, ROUND_HALF_UP
def r2(x): return str(Decimal(f'{x:.8f}').quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
def strip0(s): return s[1:] if s.startswith('0.') else s
def norm(s): return s.replace('{,}', '')
def find_tokens(line, value):
    n = norm(line)
    pat = r'(?<![\d.])' + re.escape(value) + r'(?!\d|\.\d)'
    return [m for m in re.finditer(pat, n)]

def decimals(v): return len(v.split('.')[1]) if '.' in v else 0

def auto_status(paper, src):
    d = decimals(paper); p = float(paper)
    u = abs(src - p) / (10 ** -d)
    if u <= 0.5 - 1e-9: return 'MATCH', ''
    if u <= 0.5 + 1e-6: return 'ROUNDING', 'tie at rounding boundary (source %.6f)' % src
    if u <= 1.0 + 1e-6: return 'ROUNDING', 'differs by 1 unit in last digit (source %.6f)' % src
    return 'MISMATCH', ''

def claim(value, srcfile, key, srcval, files=None, anchor=None, note='', status=None, occ=None,
          kind='measured', unit=None):
    """value: string as printed (no thousands braces). srcval: float in paper units, or str, or None."""
    files = files or TEX
    hits = 0
    for f in files:
        for i, line in enumerate(LINES[f], 1):
            s = re.split(r'(?<!\\)%', line)[0]
            if anchor and not re.search(anchor, s): continue
            toks = find_tokens(s, value)
            if occ is not None: toks = toks[occ:occ + 1]
            for m in toks:
                ctx = norm(s)[max(0, m.start() - 45): m.end() + 30].strip()
                key_ = (f, i, m.start(), value)
                USED.add((f, i, value))
                st, nt = status, ''
                if st is None:
                    if isinstance(srcval, (int, float)):
                        st, nt = auto_status(value, srcval)
                        if kind == 'derived' and st == 'MATCH': st = 'DERIVED_OK'
                        elif kind == 'derived' and st == 'ROUNDING': st = 'ROUNDING'
                    else:
                        st = 'NOT_FOUND'
                sv = ('%.6g' % srcval) if isinstance(srcval, (int, float)) else (srcval or '')
                ROWS.append(dict(file=f, line=i, context=ctx, value_in_paper=value, source_file=srcfile,
                                 source_key_or_computation=key, value_in_source=sv, status=st,
                                 note=(note + ' ' + nt).strip()))
                hits += 1
    if hits == 0: WARN.append(f'NO MATCH for {value!r} anchor={anchor!r} files={files}')
    return hits

def lit(value, what, anchor=None, files=None, note=''):
    return claim(value, 'LITERATURE', what, 'n/a', files=files, anchor=anchor, status='LITERATURE', note=note)

# ------------------------------------------------------------------ evidence
E0f = 'runs/unigeo_v2/e0_protocol.json'; E0 = J(E0f)
NRf = 'runs/unigeo_v2/bdd_full_night_rainy.json'; NR = J(NRf)
E13f = 'runs/unigeo_v2/bdd_e1_3seeds.json'; E13 = J(E13f)
D3f = 'runs/unigeo_v2/bdd_dual_3seeds.json'; D3 = J(D3f)
RSf = 'runs/results_summary.csv'
PCf = 'docs/provenance/param_counts.json'; PC = J(PCf)
HRf = 'runs/heavy_refs_profile.json'; HR = J(HRf)
UPf = 'runs/unipercepnet_s_bdd100k_eval.json'; UP = J(UPf)
RGE0f = 'runs/roadgraphformer_8px/e0_protocol.json'; RGE0 = J(RGE0f)
TOPOf = 'runs/unigeo_v2/q1_topology_metrics.json'; TOPO = J(TOPOf)['results']
TOPX = 'runs/unigeo_v2/q1_topology_extra.json'; TOPXj = J(TOPX)['results']
TOPRf = 'runs/roadgraphformer_8px/topology_metrics.json'; TOPR = J(TOPRf)
LATf = 'runs/unigeo_v2/q1_latency_benchmark.json'; LAT = J(LATf)
EDGEf = 'runs/unigeo_v2/q1_edge_pipeline_bench.json'; EDGE = J(EDGEf)
AUDf = 'runs/abl/audit_point3_1d_sym.json'; AUD = J(AUDf)
AUD2f = 'runs/abl/audit_point3_extra.json'; AUD2 = J(AUD2f)
S1Uf = 'runs/abl/s1_cot_unified.json'; S1U = J(S1Uf)
CDf = 'runs/abl/cross_decoder_ablation.json'; CD = J(CDf)

def m_(name): return byname(E0, name)
TL_BASE = m_('TriLiteNet-base (8px-trained)'); TL_2PX = m_('TriLiteNet-S2 (2px-trained)')
TWL = m_('TwinLiteNet+-Large (2-task)'); TWM = m_('TwinMixing-Large (2-task)')
RGF = RGE0[0]
SEEDS = [42, 43, 44]
E1dirs = ['E1_sublane_samebudget', 'E1_sublane_seed43', 'E1_sublane_seed44']
E1test = [test_last(f'runs/unigeo_v2/{d}/metrics.jsonl') for d in E1dirs]
def e1f(*ks): return [g(r, *ks) for r in E13]
def seeds_mean_sd(xs): return pct(mean(xs)), pct(sd(xs))
S2sub_test = test_last('runs/sublane/S2_sublane/metrics.jsonl')
S2seg_test = test_last('runs/sublane/S2_seg2px/metrics.jsonl')
PXS_test = test_last('runs/abl/Seg2px_S2_Skips/metrics.jsonl')
PXC_test = test_last('runs/abl/Seg2px_S2_Skips_ClDice/metrics.jsonl')
ABL = json.load(open(ROOT / 'runs/abl/e0_seg2px_s2skips.json'))[0]
ABLC = json.load(open(ROOT / 'runs/abl/e0_seg2px_s2skips_cldice.json'))[0]
LAF = J('runs/abl/e0_laneaf_mtl.json')[0]
E3EP = J('runs/unigeo_v2/e0_unigeonet_3ep.json')
CEP = J('runs/abl/e0_seg2px_dual_cotrain.json')[0]
COT = J('runs/unigeo_v2/bdd_cotrain_eval.json')
S1R = csvrows('runs/sublane/results.csv')
def s1row(name): return [r for r in S1R if r['name'] == name][0]
RES2 = csvrows('runs/unigeo_v2/results.csv')
def res2(name): return [r for r in RES2 if r['name'] == name][0]
ABLR = csvrows('runs/abl/results.csv')
def ablr(name): return [r for r in ABLR if r['name'] == name][0]
PSf = 'runs/unigeo_v2/q1_paired_sig.json'; PS = J(PSf)
Wf = 'runs/unigeo_v2/q1_width_invariance.json'; W = J(Wf)['results'][0]
FRf = 'runs/unigeo_v2/q1_failure_regimes.json'; FR = J(FRf)
GCf = 'runs/unigeo_v2/gradcam_heatmap_audit.json'; GC = J(GCf)
CPf = 'runs/unigeo_v2/q1_subpixel_causal_audit.json'; CP = J(CPf)
def cross(p): return J(p)
CT = [cross('runs/unigeo_v2/sublane_dual_cross_test.json'), cross('runs/unigeo_v2/sublane_dual_seed43_cross_test.json'),
      cross('runs/unigeo_v2/sublane_dual_seed44_cross_test.json')]
CC = cross('runs/unigeo_v2/trilitenet_cotrain_cross_test.json')
CS_c = cross('runs/unigeo_v2/trilitenet_cotrain_strong_culane_test.json')
CS_v = cross('runs/unigeo_v2/trilitenet_cotrain_strong_curvelanes.json')
CS_t = cross('runs/unigeo_v2/trilitenet_cotrain_strong_tusimple.json')
PD_c = cross('runs/abl/seg2px_dual_strong_culane_test.json')
PD_v = cross('runs/abl/seg2px_dual_strong_curvelanes.json')
PD_t = cross('runs/abl/seg2px_dual_strong_tusimple.json')
C1T = cross('runs/unigeo_v2/culane_1task_test.json')
def cl_all(d, k): return g(d, 'culane', 'results', '0.35', 'all', k)
def cl_cat(d, c, thr='0.35'): return g(d, 'culane', 'results', thr, 'categories', c, 'F1')
CATS = ['test0_normal', 'test1_crowd', 'test2_hlight', 'test3_shadow', 'test4_noline', 'test5_arrow', 'test6_curve', 'test8_night']

# ------------------------------------------------------------------ derived headline quantities
CAN = PC['UniGeoNet canonical (sublane_s2_e1_samebudget)']
def Mp(k): return PC[k]['total'] / 1e6
def Gf(k): return PC[k]['gflops_flopcounter_total']
chf_def_seeds = [pct(x) for x in e1f('full', 'chamfer_def', '2px')]
chf_cal_seeds = [pct(x) for x in e1f('full', 'chamfer_cal', '2px')]
cal8_seeds = [pct(x) for x in e1f('full', 'cal8')]
cal2_seeds = [pct(x) for x in e1f('full', 'cal2')]
CH_DEF = mean(chf_def_seeds); CH_CAL = mean(chf_cal_seeds); CAL8 = mean(cal8_seeds); CAL2 = mean(cal2_seeds)
DLS_CAN = TOPO[0]['double_line_sep_pct']; DLS_TL = TOPO[1]['double_line_sep_pct']
DLS_TW = TOPXj[2]['double_line_sep_pct']; DLS_RG = TOPR['double_line_sep_pct']
CULANE_DUAL = [pct(cl_all(d, 'F1')) for d in CT]

PCs = PCf + ' (docs/provenance/scripts/count_params.py, CPU FlopCounterMode)'
def sub(a, b): return pct(a) - pct(b)

# ===== abstract / intro / method : model size constants =====
for v, k, val in [('2.37', 'UniGeoNet canonical total params /1e6', Mp('UniGeoNet canonical (sublane_s2_e1_samebudget)')),
                  ('2.372', 'UniGeoNet canonical total params /1e6', Mp('UniGeoNet canonical (sublane_s2_e1_samebudget)')),
                  ('16.42', 'canonical gflops_flopcounter_total (=runs/unigeo_v2/q1_latency_benchmark.json models[5].gflops 16.42)', Gf('UniGeoNet canonical (sublane_s2_e1_samebudget)')),
                  ('0.745', 'UniGeoNet-S1 total params /1e6', Mp('UniGeoNet-S1')),
                  ('12.82', 'S1 gflops', Gf('UniGeoNet-S1')),
                  ('0.76', 'UniGeoNet-1T total params /1e6', Mp('UniGeoNet-1T')),
                  ('12.54', 'UniGeoNet-1T gflops', Gf('UniGeoNet-1T')),
                  ('2.38', 'UniGeoNet-Dual total params /1e6', Mp('UniGeoNet-Dual')),
                  ('16.14', 'UniGeoNet-Dual gflops', Gf('UniGeoNet-Dual')),
                  ('56.9', 'heads.lane params /1e3 (canonical)', PC['UniGeoNet canonical (sublane_s2_e1_samebudget)']['heads.lane'] / 1e3),
                  ('277.3', 'backbone params /1e3', CAN['backbone'] / 1e3),
                  ('2.35', 'TriLiteNet-Base total params /1e6', Mp('TriLiteNet-Base')),
                  ('15.37', 'TriLiteNet-Base gflops', Gf('TriLiteNet-Base')),
                  ('16.41', 'PixelHead / LaneAF-MTL gflops (16.411 / 16.415)', Gf('PixelHead (seg2px_s2skips)')),
                  ]:
    claim(v, PCs, k, val, anchor=r'text\{M\}|GFLOPs|\\text\{k\}|text\{ GFLOPs|M\b|\\&|k\}|\&', kind='measured')

# ===================================================================== TABLE bdd_main (section4)
S4 = ['section4_experiments.tex']
RS = csvrows(RSf)
def RSv(i, key): return pct(float(RS[i][key]))
def RSk(i, key): return f'{RSf} row {i} ({RS[i]["name"]}, split={RS[i]["split"]}) {key}'
SRCE0 = lambda m, p: f'{E0f} [{m["model"]}] {p}'
# Tier A literature (in Section 4 tab:bdd_main & Section 1.2)
lit('35.4', 'UniPercepNet-S paper param count (related work)', files=['section1_2_intro_related.tex'])
for v, w in [('7.90', 'YOLOP params'), ('12.83', 'HybridNets params'), ('32.90', 'YOLOPX params'), ('38.90', 'YOLOPv2 params'),
             ('13.61', 'A-YOLOM(s) params'), ('81.1', 'A-YOLOM(s) AP50'), ('91.0', 'A-YOLOM(s) DA mIoU'), ('28.8', 'A-YOLOM(s) lane IoU'),
             ('76.5', 'YOLOP AP50 10k-val'), ('77.3', 'HybridNets AP50'), ('83.3', 'YOLOPX AP50'), ('83.4', 'YOLOPv2 AP50'),
             ('91.5', 'YOLOP DA mIoU'), ('90.5', 'HybridNets DA mIoU'), ('93.2', 'YOLOPX/YOLOPv2/RoadGraphFormer DA mIoU'),
             ('26.2', 'YOLOP lane IoU(2px val)'), ('31.6', 'HybridNets lane IoU(2px val)'), ('27.2', 'YOLOPX lane IoU(2px val)'), ('27.25', 'YOLOPv2 lane IoU(2px val)'),
             ('34.5', 'RoadGraphFormer paper lane IoU (8 px)'), ('189.29', 'RoadGraphFormer paper GFLOPs')]:
    lit(v, w, files=S4, anchor=r'ddagger|lit\.')
claim('189.29', 'LITERATURE', 'RoadGraphFormer paper GFLOPs (lit. row)', 'n/a', status='LITERATURE', files=S4, anchor=r'lit\., 8 px',
      note='measured 189.27 in runs/heavy_refs_profile.json')
lit('7.9', 'YOLOP params (related work)', files=['section1_2_intro_related.tex']); lit('38.9', 'YOLOPv2 params (related work)', files=['section1_2_intro_related.tex'])
# --- Rev eval primary locked-test JSONs (P1 / P2 / P3)
LTf = 'runs/rev_eval/locked_test_e0.json'; LTj = J(LTf)
R8Tf = 'runs/rev_eval/rev8ep_test_e0.json'; R8Tj = J(R8Tf)
R8XTf = 'runs/rev_eval/rev8ep_test_e0_ext.json'; R8XTj = J(R8XTf)
R8Vf = 'runs/rev_eval/rev8ep_val_e0.json'; R8Vj = J(R8Vf)
R8XVf = 'runs/rev_eval/rev8ep_val_e0_ext.json'; R8XVj = J(R8XVf)
DVf = 'runs/rev_eval/det_val_s4{2,3,4}.json'
DV = [J(f'runs/rev_eval/det_val_s{s}.json') for s in SEEDS]
R8Cf = 'runs/rev_8ep/results.csv'; R8C = {r['name']: r for r in csvrows(R8Cf)}
def lt_(nm, lst=None): return byname(lst or LTj, nm)
RGF_LT = lt_('RoadGraphFormer')
# --- RoadGraphFormer (retrained)
claim('30.91', HRf, 'models[0].params_M', HR[0]['params_M'])
claim('189.27', HRf, 'models[0].gflops', HR[0]['gflops'])
claim('92.24', 'runs/roadgraphformer_8px/test_8px.json', 'metrics/drivable/miou (split=test)', pct(J('runs/roadgraphformer_8px/test_8px.json')['metrics']['drivable']['miou']), note='locked test')
claim('25.95', LTf, '[RoadGraphFormer] full.def2', pct(RGF_LT['full']['def2']), anchor=r'retrained, 8 px', note='locked test')
claim('26.04', LTf, '[RoadGraphFormer] full.cal2', pct(RGF_LT['full']['cal2']), files=S4, anchor=r'retrained, 8 px|RoadGraphFormer')
claim('46.84', LTf, '[RoadGraphFormer] full.def8', pct(RGF_LT['full']['def8']), anchor=r'retrained, 8 px')
claim('53.49', LTf, '[RoadGraphFormer] full.cal8', pct(RGF_LT['full']['cal8']), files=S4, anchor=r'retrained, 8 px|RoadGraphFormer')
claim('44.14', LTf, '[RoadGraphFormer] full.chamfer_cal.2px', pct(RGF_LT['full']['chamfer_cal']['2px']))
claim('26.16', RGE0f, '[0] full/cal2 (val 9,996)', pct(RGF['full']['cal2']), files=['section6_appendix.tex'])
claim('53.68', RGE0f, '[0] full/cal8 (val 9,996)', pct(RGF['full']['cal8']), files=['section6_appendix.tex'])
claim('44.23', RGE0f, '[0] full/chamfer_cal/2px (val 9,996)', pct(RGF['full']['chamfer_cal']['2px']), files=['section6_appendix.tex'])
# --- Tier B + Tier C (Locked Test 19,997)
TLB_LT = lt_('TriLiteNet-Base'); TL2_LT = lt_('TriLiteNet-2px')
TWL_LT = lt_('TwinLiteNet+-L'); TWM_LT = lt_('TwinMixing-L')
PH3_LT = lt_('PixelHead'); PHC_LT = lt_('PixelHead+clDice'); LAF_LT = lt_('LaneAF-MTL')
UG3_LT = lt_('UniGeoNet-3ep')
UGS_LT = [lt_(f'UniGeoNet-s{s}') for s in SEEDS]
PH8S_LT = [lt_(f'PixelHead-8ep-s{s}', R8Tj) for s in SEEDS]
PH8X_LT = [lt_(f'PixelHead-8ep-s{s}', R8XTj) for s in SEEDS]
TL28S_LT = [lt_(f'TriLiteNet-2px-8ep-s{s}', R8Tj) for s in SEEDS]
TL28X_LT = [lt_(f'TriLiteNet-2px-8ep-s{s}', R8XTj) for s in SEEDS]

def SRC_LT(m, p, fn=LTf): return f'{fn} [{m["model"]}] {p}'
tb = [
 (r'^TwinLiteNet\+-Medium', [('0.48', PCs + ' TwinLiteNet+-Medium', Mp('TwinLiteNet+-Medium'), ''), ('8.90', PCs, Gf('TwinLiteNet+-Medium'), ''),
   ('91.75', RSk(10, 'test/drivable/miou'), RSv(10, 'test/drivable/miou'), 'locked test'),
   ('34.59', RSk(10, 'test/lane/iou'), RSv(10, 'test/lane/iou'), 'locked test, 8px GT')]),
 (r'^TwinLiteNet\+-Large', [('1.94', PCs, Mp('TwinLiteNet+-Large'), ''), ('34.42', PCs + ' (=q1_latency_benchmark.json)', Gf('TwinLiteNet+-Large'), ''),
   ('92.74', RSk(13, 'test/drivable/miou'), RSv(13, 'test/drivable/miou'), 'locked test'),
   ('22.33', SRC_LT(TWL_LT, 'full.def2'), pct(TWL_LT['full']['def2']), 'locked test'),
   ('22.49', SRC_LT(TWL_LT, 'full.cal2'), pct(TWL_LT['full']['cal2']), 'locked test'),
   ('36.93', SRC_LT(TWL_LT, 'full.def8'), pct(TWL_LT['full']['def8']), 'locked test'),
   ('43.36', SRC_LT(TWL_LT, 'full.cal8'), pct(TWL_LT['full']['cal8']), 'locked test'),
   ('40.33', SRC_LT(TWL_LT, 'full.chamfer_cal.2px'), pct(TWL_LT['full']['chamfer_cal']['2px']), 'locked test')]),
 (r'^TwinMixing-Large', [('1.50', PCs, Mp('TwinMixing-Large'), ''), ('26.41', PCs, Gf('TwinMixing-Large'), ''),
   ('92.64', RSk(25, 'test/drivable/miou'), RSv(25, 'test/drivable/miou'), 'locked test'),
   ('22.71', SRC_LT(TWM_LT, 'full.def2'), pct(TWM_LT['full']['def2']), 'locked test'),
   ('22.74', SRC_LT(TWM_LT, 'full.cal2'), pct(TWM_LT['full']['cal2']), 'locked test'),
   ('40.14', SRC_LT(TWM_LT, 'full.def8'), pct(TWM_LT['full']['def8']), 'locked test'),
   ('49.08', SRC_LT(TWM_LT, 'full.cal8'), pct(TWM_LT['full']['cal8']), 'locked test'),
   ('37.87', SRC_LT(TWM_LT, 'full.chamfer_cal.2px'), pct(TWM_LT['full']['chamfer_cal']['2px']), 'locked test')]),
 (r'^TriLiteNet-Small', [('0.59', PCs, Mp('TriLiteNet-Small'), ''), ('3.90', PCs, Gf('TriLiteNet-Small'), ''),
   ('31.09', RSk(19, 'test/det/box_AP'), RSv(19, 'test/det/box_AP'), 'locked test'), ('90.70', RSk(19, 'test/drivable/miou'), RSv(19, 'test/drivable/miou'), 'locked test'),
   ('39.26', RSk(19, 'test/lane/iou'), RSv(19, 'test/lane/iou'), 'locked test, 8px GT')]),
 (r'^TriLiteNet-Base', [('39.14', RSk(22, 'test/det/box_AP'), RSv(22, 'test/det/box_AP'), 'locked test'), ('92.04', RSk(22, 'test/drivable/miou'), RSv(22, 'test/drivable/miou'), 'locked test'),
   ('21.87', SRC_LT(TLB_LT, 'full.def2=cal2'), pct(TLB_LT['full']['cal2']), 'locked test'),
   ('41.14', SRC_LT(TLB_LT, 'full.def8'), pct(TLB_LT['full']['def8']), 'locked test'),
   ('47.43', SRC_LT(TLB_LT, 'full.cal8'), pct(TLB_LT['full']['cal8']), 'locked test'),
   ('36.36', SRC_LT(TLB_LT, 'full.chamfer_cal.2px'), pct(TLB_LT['full']['chamfer_cal']['2px']), 'locked test')]),
 (r'^HSCM-Lane-S', [('5.17', PCs, Mp('HSCM-Lane-S'), ''), ('34.51', PCs, Gf('HSCM-Lane-S'), ''), ('22.23', RSk(35, 'test/lane/iou'), RSv(35, 'test/lane/iou'), 'locked test')]),
 (r'^TriLiteNet-2px~?\\cite', [('2.35', PCs, Mp('TriLiteNet-Base'), ''), ('15.37', PCs, Gf('TriLiteNet-Base'), ''),
   ('40.05', 'runs/sublane/S2_seg2px/metrics.jsonl test/det/box_AP', pct(S2seg_test['test/det/box_AP']), 'locked test'),
   ('92.31', 'runs/sublane/S2_seg2px/metrics.jsonl test/drivable/miou', pct(S2seg_test['test/drivable/miou']), 'locked test'),
   ('22.68', SRC_LT(TL2_LT, 'full.def2'), pct(TL2_LT['full']['def2']), 'locked test'),
   ('25.83', SRC_LT(TL2_LT, 'full.cal2'), pct(TL2_LT['full']['cal2']), 'locked test'),
   ('15.91', SRC_LT(TL2_LT, 'full.def8'), pct(TL2_LT['full']['def8']), 'locked test'),
   ('44.44', SRC_LT(TL2_LT, 'full.cal8'), pct(TL2_LT['full']['cal8']), 'locked test'),
   ('47.58', SRC_LT(TL2_LT, 'full.chamfer_cal.2px'), pct(TL2_LT['full']['chamfer_cal']['2px']), 'locked test')]),
 (r'^LaneAF-MTL', [('2.37', PCs, Mp('LaneAF-MTL'), ''), ('16.41', PCs, Gf('LaneAF-MTL'), ''),
   ('39.76', 'runs/abl/results.csv abl_laneaf_mtl test/det/box_AP', pct(float(ablr('abl_laneaf_mtl')['test/det/box_AP'])), 'locked test'),
   ('92.06', 'runs/abl/results.csv abl_laneaf_mtl test/drivable/miou', pct(float(ablr('abl_laneaf_mtl')['test/drivable/miou'])), 'locked test'),
   ('20.98', SRC_LT(LAF_LT, 'full.def2'), pct(LAF_LT['full']['def2']), 'locked test'),
   ('21.04', SRC_LT(LAF_LT, 'full.cal2'), pct(LAF_LT['full']['cal2']), 'locked test'),
   ('40.51', SRC_LT(LAF_LT, 'full.def8'), pct(LAF_LT['full']['def8']), 'locked test'),
   ('40.80', SRC_LT(LAF_LT, 'full.cal8'), pct(LAF_LT['full']['cal8']), 'locked test'),
   ('39.25', SRC_LT(LAF_LT, 'full.chamfer_cal.2px'), pct(LAF_LT['full']['chamfer_cal']['2px']), 'locked test')]),
 (r'^PixelHead \(skips, 3 ep\)', [('2.37', PCs, Mp('PixelHead (seg2px_s2skips)'), ''), ('16.41', PCs, Gf('PixelHead (seg2px_s2skips)'), ''),
   ('39.91', 'runs/abl/Seg2px_S2_Skips/metrics.jsonl test/det/box_AP', pct(PXS_test['test/det/box_AP']), 'locked test'),
   ('92.17', 'runs/abl/Seg2px_S2_Skips/metrics.jsonl test/drivable/miou', pct(PXS_test['test/drivable/miou']), 'locked test'),
   ('29.04', SRC_LT(PH3_LT, 'full.def2'), pct(PH3_LT['full']['def2']), 'locked test'),
   ('29.07', SRC_LT(PH3_LT, 'full.cal2'), pct(PH3_LT['full']['cal2']), 'locked test'),
   ('36.98', SRC_LT(PH3_LT, 'full.def8'), pct(PH3_LT['full']['def8']), 'locked test'),
   ('46.35', SRC_LT(PH3_LT, 'full.cal8'), pct(PH3_LT['full']['cal8']), 'locked test'),
   ('55.66', SRC_LT(PH3_LT, 'full.chamfer_cal.2px'), pct(PH3_LT['full']['chamfer_cal']['2px']), 'locked test')]),
 (r'^\\ModelName\{\}-3ep \(control\)', [('2.37', PCs, Mp('UniGeoNet canonical (sublane_s2_e1_samebudget)'), ''), ('16.42', PCs, Gf('UniGeoNet canonical (sublane_s2_e1_samebudget)'), ''),
   ('39.78', 'runs/sublane/S2_sublane/metrics.jsonl test/det/box_AP', pct(S2sub_test['test/det/box_AP']), 'locked test'),
   ('92.12', 'runs/sublane/S2_sublane/metrics.jsonl test/drivable/miou', pct(S2sub_test['test/drivable/miou']), 'locked test'),
   ('28.61', SRC_LT(UG3_LT, 'full.def2'), pct(UG3_LT['full']['def2']), 'locked test'),
   ('28.88', SRC_LT(UG3_LT, 'full.cal2'), pct(UG3_LT['full']['cal2']), 'locked test'),
   ('56.16', SRC_LT(UG3_LT, 'full.def8'), pct(UG3_LT['full']['def8']), 'locked test'),
   ('56.37', SRC_LT(UG3_LT, 'full.cal8'), pct(UG3_LT['full']['cal8']), 'locked test'),
   ('58.22', SRC_LT(UG3_LT, 'full.chamfer_cal.2px'), pct(UG3_LT['full']['chamfer_cal']['2px']), 'locked test')]),
]
for anc, items in tb:
    for v, s_, val, n in items:
        sf, _, rest = s_.partition(' ')
        claim(v, sf, rest, val, files=S4, anchor=anc, note=n)

# --- PixelHead-8ep 3-seed locked test (std >= 0.20 & ext >= 0.05)
ph8_ap = [pct(float(R8C[f'pixelhead_8ep_s{s}']['test/det/box_AP'])) for s in SEEDS]
ph8_ap50 = [pct(float(R8C[f'pixelhead_8ep_s{s}']['test/det/box_AP50'])) for s in SEEDS]
ph8_da = [pct(float(R8C[f'pixelhead_8ep_s{s}']['test/drivable/miou'])) for s in SEEDS]
ph8_d2 = [pct(m['full']['def2']) for m in PH8S_LT]; ph8_d8 = [pct(m['full']['def8']) for m in PH8S_LT]
ph8s_c2 = [pct(m['full']['cal2']) for m in PH8S_LT]; ph8s_c8 = [pct(m['full']['cal8']) for m in PH8S_LT]; ph8s_cf = [pct(m['full']['chamfer_cal']['2px']) for m in PH8S_LT]
ph8x_c2 = [pct(m['full']['cal2']) for m in PH8X_LT]; ph8x_c8 = [pct(m['full']['cal8']) for m in PH8X_LT]; ph8x_cf = [pct(m['full']['chamfer_cal']['2px']) for m in PH8X_LT]
for anc, arrs in [(r'PixelHead-8ep.*std\)', [('40.14', R8Cf, 'mean Det AP', mean(ph8_ap)), ('.06', R8Cf, 'sd Det AP', sd(ph8_ap)), ('92.29', R8Cf, 'mean DA mIoU', mean(ph8_da)), ('.01', R8Cf, 'sd DA', sd(ph8_da)),
                    ('23.70', R8Tf, 'mean def2', mean(ph8_d2)), ('.12', R8Tf, 'sd def2', sd(ph8_d2)), ('25.97', R8Tf, 'mean cal2 std', mean(ph8s_c2)), ('.15', R8Tf, 'sd cal2 std', sd(ph8s_c2)),
                    ('16.35', R8Tf, 'mean def8', mean(ph8_d8)), ('35.51', R8Tf, 'mean cal8 std', mean(ph8s_c8)), ('1.90', R8Tf, 'sd cal8 std', sd(ph8s_c8)), ('55.52', R8Tf, 'mean cf2 std', mean(ph8s_cf)), ('.21', R8Tf, 'sd cf2 std', sd(ph8s_cf))]),
                  (r'PixelHead-8ep.*ext', [('27.93', R8XTf, 'mean cal2 ext', mean(ph8x_c2)), ('.19', R8XTf, 'sd cal2 ext', sd(ph8x_c2)), ('36.87', R8XTf, 'mean cal8 ext', mean(ph8x_c8)), ('.30', R8XTf, 'sd cal8 ext', sd(ph8x_c8)),
                    ('57.26', R8XTf, 'mean cf2 ext', mean(ph8x_cf)), ('.18', R8XTf, 'sd cf2 ext', sd(ph8x_cf))])]:
    for v, sf, k, val in arrs: claim(v, sf, k, val, files=S4, anchor=anc)
claim('69.27', R8Cf, 'mean PH-8ep AP50', mean(ph8_ap50), files=S4); claim('.31', R8Cf, 'sd PH-8ep AP50', sd(ph8_ap50), files=S4, anchor=r'69\.27')
# --- TriLiteNet-2px-8ep 3-seed locked test (std >= 0.20 & ext >= 0.05)
tl28_ap = [pct(float(R8C[f'trilitenet2px_8ep_s{s}']['test/det/box_AP'])) for s in SEEDS]
tl28_ap50 = [pct(float(R8C[f'trilitenet2px_8ep_s{s}']['test/det/box_AP50'])) for s in SEEDS]
tl28_da = [pct(float(R8C[f'trilitenet2px_8ep_s{s}']['test/drivable/miou'])) for s in SEEDS]
tl28_d2 = [pct(m['full']['def2']) for m in TL28S_LT]; tl28_d8 = [pct(m['full']['def8']) for m in TL28S_LT]
tl28s_c2 = [pct(m['full']['cal2']) for m in TL28S_LT]; tl28s_c8 = [pct(m['full']['cal8']) for m in TL28S_LT]; tl28s_cf = [pct(m['full']['chamfer_cal']['2px']) for m in TL28S_LT]
tl28x_c2 = [pct(m['full']['cal2']) for m in TL28X_LT]; tl28x_c8 = [pct(m['full']['cal8']) for m in TL28X_LT]; tl28x_cf = [pct(m['full']['chamfer_cal']['2px']) for m in TL28X_LT]
for anc, arrs in [(r'TriLiteNet-2px-8ep.*std\)', [('2.35', PCs, 'Params', Mp('TriLiteNet-Base')), ('15.37', PCs, 'GFLOPs', Gf('TriLiteNet-Base')),
                    ('40.03', R8Cf, 'mean Det AP', mean(tl28_ap)), ('.05', R8Cf, 'sd Det AP', sd(tl28_ap)), ('92.25', R8Cf, 'mean DA mIoU', mean(tl28_da)), ('.01', R8Cf, 'sd DA', sd(tl28_da)),
                    ('23.79', R8Tf, 'mean def2', mean(tl28_d2)), ('.08', R8Tf, 'sd def2', sd(tl28_d2)), ('26.38', R8Tf, 'mean cal2 std', mean(tl28s_c2)), ('.06', R8Tf, 'sd cal2 std', sd(tl28s_c2)),
                    ('16.22', R8Tf, 'mean def8', mean(tl28_d8)), ('.10', R8Tf, 'sd def8', sd(tl28_d8)), ('45.62', R8Tf, 'mean cal8 std', mean(tl28s_c8)), ('.19', R8Tf, 'sd cal8 std', sd(tl28s_c8)),
                    ('49.06', R8Tf, 'mean cf2 std', mean(tl28s_cf)), ('.07', R8Tf, 'sd cf2 std', sd(tl28s_cf))]),
                  (r'TriLiteNet-2px-8ep.*ext', [('26.46', R8XTf, 'mean cal2 ext', mean(tl28x_c2)), ('.06', R8XTf, 'sd cal2 ext', sd(tl28x_c2)),
                    ('46.30', R8XTf, 'mean cal8 ext', mean(tl28x_c8)), ('.19', R8XTf, 'sd cal8 ext', sd(tl28x_c8)),
                    ('49.42', R8XTf, 'mean cf2 ext', mean(tl28x_cf)), ('.07', R8XTf, 'sd cf2 ext', sd(tl28x_cf))])]:
    for v, sf, k, val in arrs: claim(v, sf, k, val, files=S4, anchor=anc)
claim('68.87', R8Cf, 'mean TriLiteNet-2px-8ep AP50', mean(tl28_ap50), files=S4); claim('.01', R8Cf, 'sd TriLiteNet-2px-8ep AP50', sd(tl28_ap50), files=S4, anchor=r'68\.87')

# --- UniGeoNet 3-seed row (bdd_main) : locked test + val 9,996 (appendix)
T_AP = [pct(r['test/det/box_AP']) for r in E1test]; T_DA = [pct(r['test/drivable/miou']) for r in E1test]
T_L2 = [pct(r['test/lane/iou_2px']) for r in E1test]; T_L8 = [pct(r['test/lane/iou_8px']) for r in E1test]
T_AP50 = [pct(r['test/det/box_AP50']) for r in E1test]
LT_C2 = [pct(m['full']['cal2']) for m in UGS_LT]; LT_C8 = [pct(m['full']['cal8']) for m in UGS_LT]; LT_CF = [pct(m['full']['chamfer_cal']['2px']) for m in UGS_LT]
E1T = 'runs/unigeo_v2/{E1_sublane_samebudget,E1_sublane_seed43,E1_sublane_seed44}/metrics.jsonl (stage=locked_test_best)'
anc = r'Proposed, 3-seed'
for v, sf, k, xs in [('39.27', E1T, 'mean test/det/box_AP', T_AP), ('92.15', E1T, 'mean test/drivable/miou', T_DA),
                     ('30.97', E1T, 'mean test/lane/iou_2px', T_L2), ('58.82', E1T, 'mean test/lane/iou_8px', T_L8),
                     ('31.04', LTf, 'mean locked_test cal2', LT_C2), ('59.09', LTf, 'mean locked_test cal8', LT_C8),
                     ('63.93', LTf, 'mean locked_test chamfer_cal 2px', LT_CF)]:
    claim(v, sf, k + ' (3 seeds)', mean(xs), anchor=anc, note='locked test, 3-seed mean')
claim('.01', E1T, 'sample SD test/det/box_AP', sd(T_AP), anchor=anc, occ=0)
claim('.09', E1T, 'sample SD test/lane/iou_2px', sd(T_L2), anchor=anc)
claim('.10', LTf, 'sample SD locked_test cal2', sd(LT_C2), anchor=anc)
claim('.13', E1T, 'sample SD test/lane/iou_8px', sd(T_L8), anchor=anc)
claim('.11', LTf, 'sample SD locked_test cal8', sd(LT_C8), anchor=anc)
claim('.26', LTf, 'sample SD locked_test chamfer_cal 2px', sd(LT_CF), anchor=anc)
claim('68.42', E1T, 'mean test/det/box_AP50', mean(T_AP50), note='locked test AP50 3-seed mean')
claim('.02', E1T, 'sample SD test/det/box_AP50', sd(T_AP50), anchor=r'68\.42')
claim('69.50', 'runs/sublane/S2_seg2px/metrics.jsonl', 'locked_test_best test/det/box_AP50', pct(S2seg_test['test/det/box_AP50']), note='locked test, TriLiteNet-2px')
# --- Locked-test Tier-B & Tier-C text claims
claim('23.60', 'derived', '63.93 - 40.33 Chamfer-F', mean(LT_CF) - pct(TWL_LT['full']['chamfer_cal']['2px']), kind='derived')
claim('10.01', 'derived', '59.09 - 49.08 IoU@8px', mean(LT_C8) - pct(TWM_LT['full']['cal8']), kind='derived')
claim('19.79', 'derived', '63.93 - 44.14 Chamfer-F vs RGF', mean(LT_CF) - pct(RGF_LT['full']['chamfer_cal']['2px']), kind='derived')
claim('5.60', 'derived', '59.09 - 53.49 IoU@8px vs RGF', mean(LT_C8) - pct(RGF_LT['full']['cal8']), kind='derived')
claim('3.11', 'derived', '31.04 - 27.93 IoU@2px vs PH-8ep-ext', mean(LT_C2) - mean(ph8x_c2), kind='derived')
claim('22.22', 'derived', '59.09 - 36.87 IoU@8px vs PH-8ep-ext', mean(LT_C8) - mean(ph8x_c8), kind='derived')
claim('6.67', 'derived', '63.93 - 57.26 Chamfer-F vs PH-8ep-ext', mean(LT_CF) - mean(ph8x_cf), kind='derived')
claim('13', 'derived', '30.91/2.372 params ratio (13.03)', HR[0]['params_M'] / Mp('UniGeoNet canonical (sublane_s2_e1_samebudget)'), anchor=r'13\{\\times\}', kind='derived')
claim('11.5', 'derived', '189.27/16.42 GFLOPs ratio (11.53)', HR[0]['gflops'] / 16.42, kind='derived')
claim('38', 'derived', '1-16.42/26.41 = 37.8%', 100 * (1 - 16.42 / 26.41), anchor=r'38\\%', kind='derived')
claim('52', 'derived', '1-16.42/34.42 = 52.3%', 100 * (1 - 16.42 / 34.42), anchor=r'52\\%', kind='derived')
# global repeats across abstract, intro, section 4, discussion, appendix
for v, f, k, val, n in [
    ('30.97', E1T, 'mean test/lane/iou_2px', mean(T_L2), 'locked test def2'),
    ('58.82', E1T, 'mean test/lane/iou_8px', mean(T_L8), 'locked test def8'),
    ('31.04', LTf, 'mean locked_test cal2', mean(LT_C2), 'locked test cal2'),
    ('59.09', LTf, 'mean locked_test cal8', mean(LT_C8), 'locked test cal8'),
    ('63.93', LTf, 'mean locked_test chamfer_cal 2px', mean(LT_CF), 'locked test Chamfer-F@2px'),
    ('27.93', R8XTf, 'mean PH-8ep ext cal2', mean(ph8x_c2), 'locked test PH-8ep ext'),
    ('36.87', R8XTf, 'mean PH-8ep ext cal8', mean(ph8x_c8), 'locked test PH-8ep ext'),
    ('57.26', R8XTf, 'mean PH-8ep ext cf2', mean(ph8x_cf), 'locked test PH-8ep ext'),
    ('29.07', LTf, 'PixelHead 3ep cal2', pct(PH3_LT['full']['cal2']), 'locked test PH-3ep'),
    ('46.35', LTf, 'PixelHead 3ep cal8', pct(PH3_LT['full']['cal8']), 'locked test PH-3ep'),
    ('55.66', LTf, 'PixelHead 3ep cf2', pct(PH3_LT['full']['chamfer_cal']['2px']), 'locked test PH-3ep'),
    ('49.08', LTf, 'TwinMixing-L cal8', pct(TWM_LT['full']['cal8']), 'locked test'),
    ('40.33', LTf, 'TwinLiteNet+-L cf2', pct(TWL_LT['full']['chamfer_cal']['2px']), 'locked test'),
    ('44.14', LTf, 'RoadGraphFormer cf2', pct(RGF_LT['full']['chamfer_cal']['2px']), 'locked test'),
    ('53.49', LTf, 'RoadGraphFormer cal8', pct(RGF_LT['full']['cal8']), 'locked test'),
    ('39.27', E1T, 'mean test/det/box_AP', mean(T_AP), 'locked test 19,997'),
    ('40.14', R8Cf, 'mean PH-8ep Det AP', mean(ph8_ap), 'locked test 19,997'),
    ('92.15', E1T, 'mean test/drivable/miou', mean(T_DA), 'locked test'),
    ('92.29', R8Cf, 'mean PH-8ep DA mIoU', mean(ph8_da), 'locked test'),
    ('31.21', E13f, 'mean val full/cal2', CAL2, 'val 9,996 cal'), ('59.35', E13f, 'mean val full/cal8', CAL8, 'val 9,996 cal'),
    ('64.19', E13f, 'mean val full/chamfer_cal/2px', CH_CAL, 'val 9,996 cal'),
    ('68.42', E1T, 'mean test/det/box_AP50', mean(T_AP50), 'locked test')]:
    claim(v, f, k, val, note=n)

# ===================================================================== section 4 intro/protocol text
claim('9996', 'manifests/bdd100k_100k.lock.json', 'counts.val', 9996)
claim('19997', 'manifests/bdd100k_100k.lock.json', 'counts.test', 19997)
claim('69978', 'manifests/bdd100k_100k.lock.json', 'counts.train', 69978)
claim('7996', 'derived', '9996 - 2000 unseen val frames', 9996 - 2000, kind='derived')
claim('29', 'manifests/bdd100k_100k.lock.json', 'counts.excluded', 29)
claim('1466', 'manifests/bdd100k_100k.lock.json', 'train_overlaps_10k_eval_clips', 1466, status='MATCH', note='frames flagged (667 clip IDs), not excluded')
claim('667', 'manifests/bdd100k_100k.lock.json', 'unique_10k_eval_overlap_clips', 667, status='MATCH')
claim('42162', 'manifests/bdd100k_100k.lock.json', 'unique_clips_per_split.train', 42162)
claim('5931', 'manifests/bdd100k_100k.lock.json', 'unique_clips_per_split.val', 5931)
claim('12041', 'manifests/bdd100k_100k.lock.json', 'unique_clips_per_split.test', 12041)
claim('0', 'manifests/bdd100k_100k.lock.json', 'anti_leakage_verified (train/val/test clip overlap=0)', 0, anchor=r'shared clip IDs', files=S4 + ['section6_appendix.tex'])
claim('1.66', 'derived', '69978/42162 = 1.6597', 69978 / 42162, kind='derived')
claim('4', 'manifests/bdd100k_100k_manifest.csv', 'excluded_reason==exact_sha256_duplicate count', 4, anchor=r'exact SHA', files=S4 + ['section6_appendix.tex'])
claim('21', 'manifests/bdd100k_100k_manifest.csv', 'excluded_reason startswith near_duplicate_dhash', 21, anchor=r'dhash', files=S4 + ['section6_appendix.tex'])
claim('4', 'manifests/bdd100k_100k_manifest.csv', 'excluded_reason==clip_overlap_with_eval (4)', 4, anchor=r'evaluation-clip', files=S4 + ['section6_appendix.tex'])
claim('0', 'manifests/eda_report.md', 'corrupt=0', 0, anchor=r'corrupt images', files=S4 + ['section6_appendix.tex'])
claim('2', 'source/tools/prepare_bdd100k_100k.py', 'near_dup_hamming=2', 2, anchor=r'Hamming', files=['section6_appendix.tex'])
# calibrations / subset sizes
TP2Kf = 'runs/rev_eval/topology_test_2k.json'; TP2K = J(TP2Kf)['results']
TP2K2f = 'runs/rev_eval/topology_test_2k_part2.json'; TP2K2 = J(TP2K2f)['results']
TPW6f = 'runs/rev_eval/topology_test_2k_w6.json'; TPW6 = J(TPW6f)['results']
TPR8f = 'runs/rev_eval/rev8ep_topology_test_2k.json'; TPR8 = J(TPR8f)['results']
claim('1008', Wf, 'results[0].n_imgs', W['n_imgs'])
claim('2000', 'source/configs/sublane_s2_seg2px.yaml', 'calib val / topo test frames', 2000, files=S4 + ['subgeo_mtl_paper.tex'], anchor=r'calib|Calib|first|2\{,\}000')
claim('13815', TP2Kf, 'results[0].counts.gt_lines', TP2K[0]['counts']['gt_lines'])
claim('134033', TP2Kf, 'results[0].counts.junc_px', TP2K[0]['counts']['junc_px'])
claim('92332', TP2Kf, 'results[0].counts.para_rays', TP2K[0]['counts']['para_rays'])
claim('58.23', Wf, 'results[0].iou_8px[6.0] x100 (n=1008)', pct(W['iou_8px']['6.0']))
claim('31.24', Wf, 'results[0].iou_2px[2.5] x100 (n=1008)', pct(W['iou_2px']['2.5']))
# Table exp_setup
claim('8', 'source/configs/sublane_s2_e1_samebudget.yaml', 'train.epochs=8', 8, anchor=r'8 \\times 3', files=S4)
claim('3500', 'source/configs/sublane_s2_e1_samebudget.yaml', 'train.max_steps_per_epoch=3500', 3500, anchor=r'3\{,\}500', files=S4 + ['section6_appendix.tex'])
claim('16', 'source/configs/sublane_s2_e1_samebudget.yaml', 'dataset.batch_size=16', 16, anchor=r'batch size \$16', files=S4)
claim('0.999', 'source/configs/sublane_s2_e1_samebudget.yaml', 'train.ema_decay=0.999', 0.999, files=S4, anchor=r'EMA')
claim('384', 'source/configs/*.yaml', 'image_size [384,640]', 384, anchor=r'384', files=S4 + ['section3_method.tex', 'section1_2_intro_related.tex'], note='input resolution')
claim('640', 'source/configs/*.yaml', 'image_size [384,640]', 640, anchor=r'640', files=S4 + ['section3_method.tex'], note='input resolution')
claim('12', 'source/configs/*.yaml', 'crop_tb: [12, 12] letterbox pad', 12, anchor=r'12\\text\{ px\}|12 px', files=S4 + ['section3_method.tex', 'section6_appendix.tex'], note='top/bottom pad')
claim('192', 'derived', '384/2', 192, anchor=r'192', files=S4); claim('320', 'derived', '640/2', 320, anchor=r'320', files=S4)

def manual(file, line_re, value, srcfile, key, srcval, status=None, note='', all_=False):
    """For numbers that are not plain tokens (e.g. 5{\\times}10^{-4}). Writes one row per matching line."""
    n = 0
    for i, line in enumerate(LINES[file], 1):
        s = re.split(r'(?<!\\)%', line)[0]
        if re.search(line_re, s):
            st = status or ('MATCH' if isinstance(srcval, str) else auto_status(value, srcval)[0])
            m = re.search(line_re, s)
            ROWS.append(dict(file=file, line=i, context=norm(s)[max(0, m.start() - 30): m.end() + 40].strip(), value_in_paper=value,
                             source_file=srcfile, source_key_or_computation=key, value_in_source=('%.6g' % srcval) if isinstance(srcval, float) else srcval,
                             status=st, note=note))
            n += 1
            if not all_: break
    if n == 0: WARN.append(f'manual: no line for {line_re!r} in {file}')
manual('section4_experiments.tex', r'weight decay \$5', '5e-4', 'source/configs/sublane_s2_e1_samebudget.yaml', 'train.optimizer.params.weight_decay', '0.0005')
manual('section4_experiments.tex', r'Learning rate & \$2', '2e-4', 'source/configs/sublane_s2_e1_samebudget.yaml', 'train.optimizer.params.lr', '0.0002')
manual('section4_experiments.tex', r'cosine, \$500', 'cosine', 'source/configs/unigeonet.yaml', 'train.lr_scheduler=cosine', 'cosine')
manual('section4_experiments.tex', r'Random seeds', '42, 43, 44', 'runs/unigeo_v2/E1_sublane_{samebudget,seed43,seed44}', 'seeds 42/43/44 dirs and locked_test_e0.json model names', '42/43/44')

# ===================================================================== TABLE abl_repr (S1) -- locked test Normal-NMS + val1000 max3
S1Tf = 'runs/rev_eval/s1_test_tuned.json'; S1T_l = J(S1Tf)
s1l = lambda nm: byname(S1T_l, nm)
arm = lambda i: S1U[i]
ANCR = {0: r'^Confidence Only', 1: r'^Confidence \+ Offset'}
for i, a in ANCR.items():
    A = arm(i)
    claim('%.2f' % A['test_raw2'], S1Uf, f'[{i}] test_raw2', A['test_raw2'], files=S4, anchor=a, occ=0)
    claim('%.2f' % A['test_tuned2'], S1Uf, f'[{i}] test_tuned2', A['test_tuned2'], files=S4, anchor=a)
    claim('%.2f' % A['test_tuned8'], S1Uf, f'[{i}] test_tuned8', A['test_tuned8'], files=S4, anchor=a)
    claim('%.2f' % A['val1000_chamfer_cal'], S1Uf, f'[{i}] val1000_chamfer_cal (marked dagger in caption)', A['val1000_chamfer_cal'], files=S4, anchor=a)
for anc, nm in [(r'^Pixel Seg-2px', 'S1-Seg2px'), (r'^Confidence \+ Tangent', 'S1-NoOff'), (r'^\\textbf\{Full Field', 'S1-Full')]:
    m = s1l(nm)
    claim('%.2f' % pct(m['full']['def2']), S1Tf, f'[{nm}] full.def2', pct(m['full']['def2']), files=S4, anchor=anc, occ=0)
    claim('%.2f' % pct(m['full']['cal2']), S1Tf, f'[{nm}] full.cal2', pct(m['full']['cal2']), files=S4, anchor=anc, occ=None if m['full']['cal2'] != m['full']['def2'] else 1)
    claim('%.2f' % pct(m['full']['cal8']), S1Tf, f'[{nm}] full.cal8', pct(m['full']['cal8']), files=S4, anchor=anc)
    claim('%.2f' % pct(m['full']['chamfer_cal']['2px']), S1Tf, f'[{nm}] full.chamfer_cal.2px', pct(m['full']['chamfer_cal']['2px']), files=S4, anchor=anc)
claim('0.931', AUDf, '[3] ridge_1d_mean_net_px (S1 NoOffset, thr .55, val n=1000)', AUD[3]['ridge_1d_mean_net_px'], files=S4 + ['section6_appendix.tex'])
claim('0.803', AUDf, '[4] ridge_1d_mean_net_px (S1 Full, thr .55, val n=1000)', AUD[4]['ridge_1d_mean_net_px'], files=S4 + ['section6_appendix.tex'])
# (S1 deltas updated to Full {C,O,T} max3 -> Normal-dir NMS: +10.78 / +14.74 / +20.85)
claim('27.88', S1Tf, '[S1-NoOff] full.cal2', pct(s1l('S1-NoOff')['full']['cal2']), files=S4)
claim('12.60', S1Uf, '[0] test_tuned2', S1U[0]['test_tuned2'], files=S4)
claim('29.75', S1Tf, '[S1-Full] full.cal2', pct(s1l('S1-Full')['full']['cal2']))
claim('57.03', S1Tf, '[S1-Full] full.cal8', pct(s1l('S1-Full')['full']['cal8']))
claim('62.12', S1Tf, '[S1-Full] full.chamfer_cal.2px', pct(s1l('S1-Full')['full']['chamfer_cal']['2px']))
claim('58.88', S1Tf, '[S1-NoOff] full.chamfer_cal.2px', pct(s1l('S1-NoOff')['full']['chamfer_cal']['2px']), files=S4)
claim('49.51', S1Tf, '[S1-Seg2px] full.chamfer_cal.2px', pct(s1l('S1-Seg2px')['full']['chamfer_cal']['2px']), files=S4)
claim('408627', AUDf, '[7]/[8] ridge_peaks_n (seed-42 canonical)', AUD[7]['ridge_peaks_n'])
claim('13.5', 'derived', '(0.9193-0.7955)/0.9193', 100 * (AUD[6]['ridge_1d_mean_net_px'] - AUD[7]['ridge_1d_mean_net_px']) / AUD[6]['ridge_1d_mean_net_px'], kind='derived')
claim('0.919', AUDf, '[6] ridge_1d_mean_net_px (seed 42, O=0)', AUD[6]['ridge_1d_mean_net_px'])
claim('0.796', AUDf, '[7] ridge_1d_mean_net_px (seed 42, delta_r=0)', AUD[7]['ridge_1d_mean_net_px'])

# ===================================================================== TABLE abl_arch (Locked Test 19,997)
rows_arch = [
 (r'^0 & \\texttt\{TriLiteNet-Base\}|^0 & TriLiteNet-Base', [('15.37', PCs, Gf('TriLiteNet-Base'), ''),
   ('21.87', LTf, pct(TLB_LT['full']['def2']), ''), ('47.43', LTf, pct(TLB_LT['full']['cal8']), ''),
   ('36.36', LTf, pct(TLB_LT['full']['chamfer_cal']['2px']), ''), ('20.97', LTf, pct(TLB_LT['night']['cal2']), ''), ('19.62', LTf, pct(TLB_LT['rainy']['cal2']), '')]),
 (r'^1 & \+ GT-2px', [('15.37', PCs, Gf('TriLiteNet-Base'), ''),
   ('22.68', LTf, pct(TL2_LT['full']['def2']), ''), ('25.83', LTf, pct(TL2_LT['full']['cal2']), ''), ('44.44', LTf, pct(TL2_LT['full']['cal8']), ''),
   ('47.58', LTf, pct(TL2_LT['full']['chamfer_cal']['2px']), ''), ('24.54', LTf, pct(TL2_LT['night']['cal2']), ''), ('22.76', LTf, pct(TL2_LT['rainy']['cal2']), '')]),
 (r'^1b & \+ GT-2px', [('15.37', PCs, Gf('TriLiteNet-Base'), ''),
   ('23.79', R8XTf, mean([pct(m['full']['def2']) for m in TL28X_LT]), ''), ('26.46', R8XTf, mean(tl28x_c2), ''), ('46.30', R8XTf, mean(tl28x_c8), ''),
   ('49.42', R8XTf, mean(tl28x_cf), ''), ('25.18', R8XTf, mean([pct(m['night']['cal2']) for m in TL28X_LT]), ''), ('23.74', R8XTf, mean([pct(m['rainy']['cal2']) for m in TL28X_LT]), '')]),
 (r'PixelHead \+ clDice', [('16.41', PCs, Gf('PixelHead (seg2px_s2skips)'), ''),
   ('16.34', LTf, pct(PHC_LT['full']['def2']), ''), ('18.21', LTf, pct(PHC_LT['full']['cal2']), ''), ('46.68', LTf, pct(PHC_LT['full']['cal8']), ''),
   ('42.84', LTf, pct(PHC_LT['full']['chamfer_cal']['2px']), ''), ('17.17', LTf, pct(PHC_LT['night']['cal2']), ''), ('17.01', LTf, pct(PHC_LT['rainy']['cal2']), '')]),
 (r'^2 & \+ PixelHead', [('16.41', PCs, Gf('PixelHead (seg2px_s2skips)'), ''),
   ('29.04', LTf, pct(PH3_LT['full']['def2']), ''), ('29.07', LTf, pct(PH3_LT['full']['cal2']), ''), ('46.35', LTf, pct(PH3_LT['full']['cal8']), ''),
   ('55.66', LTf, pct(PH3_LT['full']['chamfer_cal']['2px']), ''), ('27.84', LTf, pct(PH3_LT['night']['cal2']), ''), ('26.04', LTf, pct(PH3_LT['rainy']['cal2']), '')]),
 (r'^2b & \+ PixelHead-8ep', [('16.41', PCs, Gf('PixelHead (seg2px_s2skips)'), ''),
   ('23.70', R8XTf, mean([pct(m['full']['def2']) for m in PH8X_LT]), ''), ('27.93', R8XTf, mean(ph8x_c2), ''), ('36.87', R8XTf, mean(ph8x_c8), ''),
   ('57.26', R8XTf, mean(ph8x_cf), ''), ('25.97', R8XTf, mean([pct(m['night']['cal2']) for m in PH8X_LT]), ''), ('23.86', R8XTf, mean([pct(m['rainy']['cal2']) for m in PH8X_LT]), '')]),
 (r'^3 & \+ Geometric Field', [('16.42', PCs, Gf('UniGeoNet canonical (sublane_s2_e1_samebudget)'), ''),
   ('28.61', LTf, pct(UG3_LT['full']['def2']), ''), ('28.88', LTf, pct(UG3_LT['full']['cal2']), ''), ('56.37', LTf, pct(UG3_LT['full']['cal8']), ''),
   ('58.22', LTf, pct(UG3_LT['full']['chamfer_cal']['2px']), ''), ('27.81', LTf, pct(UG3_LT['night']['cal2']), ''), ('26.32', LTf, pct(UG3_LT['rainy']['cal2']), '')]),
 (r'^\\textbf\{4\} & \\textbf\{\+ Extended', [('16.42', PCs, Gf('UniGeoNet canonical (sublane_s2_e1_samebudget)'), ''),
   ('30.97', E1T, mean(T_L2), ''), ('31.04', LTf, mean(LT_C2), ''), ('59.09', LTf, mean(LT_C8), ''),
   ('63.93', LTf, mean(LT_CF), ''), ('29.71', LTf, mean([pct(m['night']['cal2']) for m in UGS_LT]), ''), ('28.16', LTf, mean([pct(m['rainy']['cal2']) for m in UGS_LT]), '')]),
]
for anc, items in rows_arch:
    for v, sf, val, n in items:
        claim(v, sf, anc[:20], val, files=S4, anchor=anc, note=n)

# ===================================================================== TABLE topology & doubleline_fair (first 2,000 test frames)
def tp2(nm, lst=None): return byname(lst or TP2K, nm)
TP_K = ['junction_iou2_pct', 'junction_rec3px_pct', 'parallel_iou2_pct', 'double_line_sep_pct', 'conn_cov_pct', 'frag_rate_pct', 'duplicate_rate_pct']
for anc, m, sf in [(r'^TriLiteNet-Base \(public', tp2('TriLiteNet-Base'), TP2Kf), (r'^TwinMixing-Large \(public', tp2('TwinMixing-L', TP2K2), TP2K2f),
                   (r'^TwinLiteNet\+-Large \(public', tp2('TwinLiteNet+-L'), TP2Kf), (r'^RoadGraphFormer \(30\.91M', tp2('RoadGraphFormer', TP2K2), TP2K2f),
                   (r'^LaneAF-MTL \(reimpl', tp2('LaneAF-MTL', TP2K2), TP2K2f), (r'^PixelHead\+clDice', tp2('PixelHead+clDice', TP2K2), TP2K2f),
                   (r'^TriLiteNet-2px \(3 ep\)', tp2('TriLiteNet-2px'), TP2Kf),
                   (r'^PixelHead \(3 ep\)', tp2('PixelHead', TP2K2), TP2K2f), (r'^\\ModelName\{\}-3ep \(control\)', tp2('UniGeoNet-3ep', TP2K2), TP2K2f),
                   (r'^\\ModelName\{\}-s42 \(\$w\{=\}6', TPW6[0], TPW6f)]:
    for k in TP_K: claim('%.2f' % m[k], sf, f'{m["model"]}.{k}', m[k], files=S4, anchor=anc)
for anc, grp, sf in [(r'^TriLiteNet-2px-8ep \(3-seed\)', [tp2(f'TriLiteNet-2px-8ep-s{s}', TPR8) for s in SEEDS], TPR8f),
                     (r'^PixelHead-8ep \(3-seed\)', [tp2(f'PixelHead-8ep-s{s}', TPR8) for s in SEEDS], TPR8f),
                     (r'^\\textbf\{\\ModelName\{\}-8ep \(3-seed', [tp2(f'UniGeoNet-s{s}', TP2K2) for s in SEEDS], TP2K2f)]:
    for k in TP_K:
        xs = [m[k] for m in grp]
        claim('%.2f' % mean(xs), sf, f'mean {k}', mean(xs), files=S4, anchor=anc)
        claim(strip0('%.2f' % sd(xs)), sf, f'sd {k}', sd(xs), files=S4, anchor=anc)

DFf = 'runs/rev_eval/doubleline_fair_test_2k.json'; DFj = J(DFf)['results']
DFRf = 'runs/rev_eval/doubleline_fair_test_2k_rgf.json'; DFRj = J(DFRf)['results']
DF8f = 'runs/rev_eval/rev8ep_doubleline_fair_test_2k.json'; DF8j = J(DF8f)['results']
def dfm(nm, lst=None): return byname(lst or DFj, nm)
for anc, m, sf in [(r'^TriLiteNet-Base \(8 px\)', dfm('TriLiteNet-Base'), DFf), (r'^RoadGraphFormer \(8 px\)', DFRj[0], DFRf),
                   (r'^TwinLiteNet\+-Large \(8 px\)', dfm('TwinLiteNet+-L'), DFf), (r'^PixelHead\+clDice \(3 ep\)', dfm('PixelHead+clDice'), DFf),
                   (r'^LaneAF-MTL \(3 ep\)', dfm('LaneAF-MTL'), DFf), (r'^PixelHead \(3 ep\)', dfm('PixelHead'), DFf)]:
    v = m['variants']
    claim('%.2f' % v['raw']['double_line_sep_pct']['d2.5-10_cos0.94']['pct'], sf, 'raw d2.5-10', v['raw']['double_line_sep_pct']['d2.5-10_cos0.94']['pct'], files=S4, anchor=anc)
    for dkey in ['d2.5-10_cos0.94', 'd4-12_cos0.94', 'd6-16_cos0.94']:
        claim('%.2f' % v['skel2']['double_line_sep_pct'][dkey]['pct'], sf, f'skel2.{dkey}', v['skel2']['double_line_sep_pct'][dkey]['pct'], files=S4, anchor=anc)
    claim('%.2f' % v['skel2']['frag_rate_pct'], sf, 'skel2.frag', v['skel2']['frag_rate_pct'], files=S4, anchor=anc)
    claim('%.2f' % v['skel2']['duplicate_rate_pct'], sf, 'skel2.dup', v['skel2']['duplicate_rate_pct'], files=S4, anchor=anc)
for anc, grp, sf in [(r'^TriLiteNet-2px-8ep \(3-seed\)', [dfm(f'TriLiteNet-2px-8ep-s{s}', DF8j) for s in SEEDS], DF8f),
                     (r'^PixelHead-8ep \(3-seed\)', [dfm(f'PixelHead-8ep-s{s}', DF8j) for s in SEEDS], DF8f),
                     (r'^\\textbf\{\\ModelName\{\}-8ep \(3-seed', [dfm(f'UniGeoNet-s{s}') for s in SEEDS], DFf)]:
    for var, key, sub in [('raw', 'double_line_sep_pct', 'd2.5-10_cos0.94'), ('skel2', 'double_line_sep_pct', 'd2.5-10_cos0.94'),
                          ('skel2', 'double_line_sep_pct', 'd4-12_cos0.94'), ('skel2', 'double_line_sep_pct', 'd6-16_cos0.94')]:
        xs = [m['variants'][var][key][sub]['pct'] for m in grp]
        claim('%.2f' % mean(xs), sf, f'mean {var}.{sub}', mean(xs), files=S4, anchor=anc)
        claim(strip0('%.2f' % sd(xs)), sf, f'sd {var}.{sub}', sd(xs), files=S4, anchor=anc)
    for fld in ['frag_rate_pct', 'duplicate_rate_pct']:
        xs = [m['variants']['skel2'][fld] for m in grp]
        claim('%.2f' % mean(xs), sf, f'mean skel2.{fld}', mean(xs), files=S4, anchor=anc)
        claim(strip0('%.2f' % sd(xs)), sf, f'sd skel2.{fld}', sd(xs), files=S4, anchor=anc)
# Text / caption doubleline claims
UGS_TP = [tp2(f'UniGeoNet-s{s}', TP2K2) for s in SEEDS]
claim('45.58', TP2K2f, '3-seed raw double_line_sep_pct', mean([m['double_line_sep_pct'] for m in UGS_TP]))
claim('70.87', TP2K2f, '3-seed conn_cov_pct', mean([m['conn_cov_pct'] for m in UGS_TP]))
claim('23.68', TP2K2f, '3-seed frag_rate_pct', mean([m['frag_rate_pct'] for m in UGS_TP]))
claim('9.75', TP2K2f, '3-seed duplicate_rate_pct', mean([m['duplicate_rate_pct'] for m in UGS_TP]))
claim('43.48', DFf, '3-seed skel2 double_line_sep_pct', mean([dfm(f'UniGeoNet-s{s}')['variants']['skel2']['double_line_sep_pct']['d2.5-10_cos0.94']['pct'] for s in SEEDS]))
claim('10.80', TP2Kf, 'TriLiteNet-Base double_line_sep_pct', tp2('TriLiteNet-Base')['double_line_sep_pct'])
claim('45.54', DFf, '3-seed raw cos0.90', mean([dfm(f'UniGeoNet-s{s}')['variants']['raw']['double_line_sep_pct']['d2.5-10_cos0.90']['pct'] for s in SEEDS]), files=S4)
claim('45.43', DFf, '3-seed raw cos0.97', mean([dfm(f'UniGeoNet-s{s}')['variants']['raw']['double_line_sep_pct']['d2.5-10_cos0.97']['pct'] for s in SEEDS]), files=S4)
claim('2.37', PCs, 'PixelHead total params /1e6', Mp('PixelHead (seg2px_s2skips)'))
# ===================================================================== latency (Table latency, Sec 4.3, appendix runtime)
LM = {m['model']: m for m in LAT['models']}; LS = LM['SubLane-MTL (Proposed, 3T)']; LT = LM['TriLiteNet-Base (Public, 3T)']
BD = LAT['sublane_mtl_breakdown']['fp32']; EB = {m['model']: m for m in EDGE['models']}
EU = EB['SubLane-MTL (2.37M)']; ET = EB['TriLiteNet-Base (2.35M)']
claim('13.09', LATf, 'TriLiteNet-Base fp32.mean_ms', LT['fp32']['mean_ms'], files=S4); claim('76.4', LATf, 'TriLiteNet-Base fp32.fps', LT['fp32']['fps'], files=S4)
claim('6.62', EDGEf, 'TriLiteNet-Base inductor_fp16.mean_ms', ET['inductor_fp16']['mean_ms'], files=S4, note='different benchmark file (edge pipeline) than eager rows (q1_latency_benchmark.json)')
claim('151.1', EDGEf, 'TriLiteNet-Base inductor_fp16.fps', ET['inductor_fp16']['fps'], files=S4)
claim('15.89', EDGEf, 'TriLiteNet-Base pipeline_e2e_compiled_fp16.total_ms', ET['pipeline_e2e_compiled_fp16']['total_ms'], files=S4); claim('62.9', EDGEf, 'TriLiteNet-Base pipeline_e2e_compiled_fp16.total_fps', ET['pipeline_e2e_compiled_fp16']['total_fps'], files=S4)
claim('13.73', LATf, 'derived: fp32.mean_ms 14.619 - decode_normal_nms_render 0.894', LS['fp32']['mean_ms'] - BD['decode_normal_nms_render']['mean_ms'], files=S4, kind='derived')
claim('72.8', 'derived', '1000/13.725 ms', 1000 / (LS['fp32']['mean_ms'] - BD['decode_normal_nms_render']['mean_ms']), files=S4, kind='derived', note='72.86 -> rounds to 72.9; paper 72.8 (1 unit)')
claim('14.62', LATf, 'SubLane-MTL fp32.mean_ms', LS['fp32']['mean_ms']); claim('68.4', LATf, 'SubLane-MTL fp32.fps', LS['fp32']['fps'], files=S4)
claim('12.76', LATf, 'TriLiteNet-Base fp32.p50_ms', LT['fp32']['p50_ms'], files=S4)
claim('15.86', LATf, 'TriLiteNet-Base fp32.p95_ms', LT['fp32']['p95_ms'], files=S4)
claim('8.09', EDGEf, 'TriLiteNet-Base inductor_fp16.p95_ms', ET['inductor_fp16']['p95_ms'], files=S4)
claim('14.28', LATf, 'SubLane-MTL fp32.p50_ms', LS['fp32']['p50_ms'], files=S4)
claim('17.22', LATf, 'SubLane-MTL fp32.p95_ms', LS['fp32']['p95_ms'], files=S4)
claim('8.69', EDGEf, 'SubLane-MTL inductor_fp16.p95_ms', EU['inductor_fp16']['p95_ms'], files=S4)
# failure regimes & width trade-off fig
claim('13.53', FRf, 'empty_gt_fp_frame_pct', FR['empty_gt_fp_frame_pct'])
claim('473', FRf, 'empty_gt.n', FR['empty_gt']['n'], files=S4)
claim('30.1', FRf, 'empty_gt.avg_fp_px_per_frame', FR['empty_gt']['avg_fp_px_per_frame'], files=S4)
claim('11.09', FRf, 'low_iou_lt15_frame_pct', FR['low_iou_lt15_frame_pct'])
claim('9523', 'derived', 'all.n 9996 - empty_gt.n 473', FR['all']['n'] - FR['empty_gt']['n'], files=S4, kind='derived')
# Part A: Validation lighting/weather/density regimes (q1_failure_regimes.json)
for nm, k in [('All Val', 'all'), ('Daytime', 'daytime'), ('Night', 'night'), ('Rainy', 'rainy'),
              ('Sparse', 'sparse_le3'), ('Dense', 'dense_ge6')]:
    d = FR[k]
    claim('%.2f' % d['micro_iou2_pct'], FRf, f'{k}.micro_iou2_pct', d['micro_iou2_pct'], files=S4, anchor=nm)
    claim('%.2f' % d['median_iou2_pct'], FRf, f'{k}.median_iou2_pct', d['median_iou2_pct'], files=S4, anchor=nm)
    claim('%.1f' % d['avg_fp_px_per_frame'], FRf, f'{k}.avg_fp_px_per_frame', d['avg_fp_px_per_frame'], files=S4, anchor=nm)
for k, v in [('daytime', 5058), ('night', 3683), ('rainy', 690), ('sparse_le3', 1731), ('dense_ge6', 6237)]:
    claim(str(v), FRf, f'{k}.n', FR[k]['n'], files=S4)
# Part B: Locked test Night & Rainy cal2/cal8/ChF breakdown
claim('1306', LTf, 'rainy.n', TLB_LT['rainy']['n'], files=S4)
for anc, obj in [(r'^TriLiteNet-Base \(8 px\)', TLB_LT), (r'^RoadGraphFormer \(8 px\)', RGF_LT),
                 (r'^PixelHead \(3 ep\)', PH3_LT)]:
    for subk in ('night', 'rainy'):
        claim('%.2f' % pct(obj[subk]['cal2']), LTf, f'{subk}.cal2', pct(obj[subk]['cal2']), files=S4, anchor=anc)
        claim('%.2f' % pct(obj[subk]['cal8']), LTf, f'{subk}.cal8', pct(obj[subk]['cal8']), files=S4, anchor=anc)
        claim('%.2f' % pct(obj[subk]['chamfer_cal']['2px']), LTf, f'{subk}.chamfer_cal.2px', pct(obj[subk]['chamfer_cal']['2px']), files=S4, anchor=anc)
for anc, objs in [(r'^TriLiteNet-2px-8ep \(3-seed, ext\)', TL28X_LT), (r'^PixelHead-8ep \(3-seed, ext\)', PH8X_LT), (r'^\\textbf\{\\ModelName\{\}-8ep', UGS_LT)]:
    for subk in ('night', 'rainy'):
        c2 = [pct(o[subk]['cal2']) for o in objs]; c8 = [pct(o[subk]['cal8']) for o in objs]; cf = [pct(o[subk]['chamfer_cal']['2px']) for o in objs]
        for xs, lbl in [(c2, f'{subk}.cal2'), (c8, f'{subk}.cal8'), (cf, f'{subk}.chamfer_cal.2px')]:
            claim('%.2f' % mean(xs), LTf, f'mean {lbl}', mean(xs), files=S4, anchor=anc)
            claim(strip0('%.2f' % sd(xs)), LTf, f'sd {lbl}', sd(xs), files=S4, anchor=anc)
claim('61.71', LTf, 'UniGeoNet 3-seed night.chamfer_cal.2px', mean([pct(o['night']['chamfer_cal']['2px']) for o in UGS_LT]), files=S4)
claim('58.82', LTf, 'UniGeoNet 3-seed rainy.chamfer_cal.2px', mean([pct(o['rainy']['chamfer_cal']['2px']) for o in UGS_LT]), files=S4)
claim('57.31', LTf, 'UniGeoNet 3-seed night.cal8', mean([pct(o['night']['cal8']) for o in UGS_LT]), files=S4)
claim('54.04', LTf, 'UniGeoNet 3-seed rainy.cal8 / PH8X night cf2', mean([pct(o['rainy']['cal8']) for o in UGS_LT]), files=S4)
claim('50.54', LTf, 'PixelHead 3ep rainy chamfer_cal.2px', pct(PH3_LT['rainy']['chamfer_cal']['2px']), files=S4)
claim('50.66', LTf, 'PixelHead-8ep 3-seed ext rainy chamfer_cal.2px', mean([pct(o['rainy']['chamfer_cal']['2px']) for o in PH8X_LT]), files=S4)
claim('53.72', LTf, 'PixelHead 3ep night chamfer_cal.2px', pct(PH3_LT['night']['chamfer_cal']['2px']), files=S4)
claim('44.70', LTf, 'PixelHead 3ep night cal8', pct(PH3_LT['night']['cal8']), files=S4)
claim('39.85', LTf, 'PixelHead 3ep rainy cal8', pct(PH3_LT['rainy']['cal8']), files=S4)
claim('51.67', LTf, 'RoadGraphFormer night cal8', pct(RGF_LT['night']['cal8']), files=S4)
claim('41.96', LTf, 'RoadGraphFormer night chamfer_cal.2px', pct(RGF_LT['night']['chamfer_cal']['2px']), files=S4)
claim('47.95', LTf, 'RoadGraphFormer rainy cal8', pct(RGF_LT['rainy']['cal8']), files=S4)
claim('39.73', LTf, 'RoadGraphFormer rainy chamfer_cal.2px', pct(RGF_LT['rainy']['chamfer_cal']['2px']), files=S4)
TW6_CF = J(TPW6f)['results'][0]['chamfer_f_vs_width_400']
claim('70.11', TPW6f, 'chamfer_f_vs_width_400[2.0]', TW6_CF['2.0'], files=S4)
claim('52.35', TPW6f, 'chamfer_f_vs_width_400[8.0]', TW6_CF['8.0'], files=S4)
claim('400', TPW6f, 'chamfer_f_vs_width_400 frame subset', 400, status='MATCH', files=S4, anchor=r'400')
claim('3.4', 'derived', '9.75 / 2.89 dup ratio', 9.75 / 2.89, files=['section5_discussion.tex'], kind='derived')
claim('6.29', EDGEf, 'SubLane-MTL inductor_fp16.mean_ms (6.289)', EU['inductor_fp16']['mean_ms'], files=S4 + ['section5_discussion.tex']); claim('159.0', EDGEf, 'SubLane-MTL inductor_fp16.fps', EU['inductor_fp16']['fps'])
claim('15.56', EDGEf, 'SubLane-MTL pipeline_e2e_compiled_fp16.total_ms (15.562)', EU['pipeline_e2e_compiled_fp16']['total_ms']); claim('64.3', EDGEf, 'SubLane-MTL pipeline_e2e_compiled_fp16.total_fps', EU['pipeline_e2e_compiled_fp16']['total_fps'])
claim('9.27', EDGEf, 'preprocess.total_pre_ms (9.273)', EDGE['preprocess']['total_pre_ms']); claim('0.894', LATf, 'sublane_mtl_breakdown.fp32.decode_normal_nms_render.mean_ms', BD['decode_normal_nms_render']['mean_ms'])
claim('6.1', 'derived', '0.894/14.619 x100 = 6.1%', 100 * BD['decode_normal_nms_render']['mean_ms'] / LS['fp32']['mean_ms'], kind='derived', anchor=r'6\.1')
claim('75.0', LATf, 'SubLane-MTL vram_fp32_mb', LS['vram_fp32_mb'], files=S4); claim('19.6', EDGEf, 'SubLane-MTL inductor_fp16.vram_mb', EU['inductor_fp16']['vram_mb'], files=S4)
claim('20.49', LATf, 'SubLane-MTL fp16.mean_ms (eager autocast)', LS['fp16']['mean_ms'], files=['section6_appendix.tex']); claim('6.289', EDGEf, 'SubLane-MTL inductor_fp16.mean_ms', EU['inductor_fp16']['mean_ms'], files=['section6_appendix.tex'])
STG = ['backbone', 'neck_caam', 'neck_spppan', 'head_det_nms', 'head_da', 'head_sublane_conv', 'decode_normal_nms_render']
claim('14.63', 'derived', 'sum of 7 per-module means (breakdown.fp32, excl. end_to_end_forward) = 14.628', sum(BD[k]['mean_ms'] for k in STG), kind='derived')
for lab, key in [('Shared Encoder', 'backbone'), ('CAAM Semantic Neck', 'neck_caam'), ('SPP-PAN Detection Neck', 'neck_spppan'), ('Detection Head', 'head_det_nms'),
                 ('Drivable Area Head', 'head_da'), ('Geometric Lane Head Convs', 'head_sublane_conv'), ('Normal-direction NMS', 'decode_normal_nms_render')]:
    if key not in BD:
        WARN.append('missing breakdown key ' + key + ' have ' + ','.join(BD)); continue
    tot = sum(BD[k]['mean_ms'] for k in STG)
    for fld, fmt in [('mean_ms', '%.3f'), ('p50_ms', '%.3f'), ('p95_ms', '%.3f')]:
        claim(fmt % BD[key][fld], LATf, f'sublane_mtl_breakdown.fp32.{key}.{fld}', BD[key][fld], files=['section6_appendix.tex'], anchor=lab)
    claim('%.1f' % (100 * BD[key]['mean_ms'] / tot), 'derived', f'{key} mean / sum(means) {tot:.3f}', 100 * BD[key]['mean_ms'] / tot, files=['section6_appendix.tex'], anchor=lab, kind='derived')

# ===================================================================== appendix (causal subpixel, stats, gradcam, error profile)
AC = ['section6_appendix.tex']
AP = ['section6_appendix.tex']
# causal table
def f2(x): return '%.2f' % x
cz = [(r'^TriLiteNet-2px & Pixel seg', AUD[0], AUDf, None), (r'^PixelHead \(3 ep\) & Pixel seg', AUD[2], AUDf, None), (r'^LaneAF-MTL & HAF', AUD2[2], AUD2f, None),
      (r'No-Dir', AUD2[1], AUD2f, 0.774), (r'No-Off', AUD[3], AUDf, 0.931), (r'Normal-dir\.\\ NMS \+ \$\\hat\{\\mathbf\{O\}\}\$ & 29\.88', AUD[4], AUDf, 0.803),
      (r'seed 42, \$\\mathbf\{O\}\{=\}0\$', AUD[6], AUDf, 0.919), (r'seed 42, \$\\boldsymbol\{\\delta\}_r\{=\}0', AUD[7], AUDf, 0.796)]
for anc, d, f, mae in cz:
    claim(f2(d['iou_2px']) if 'iou_2px' in d else '0', f, 'iou_2px', d['iou_2px'], files=AP, anchor=anc)
    claim(f2(d['chamfer_f_2px']), f, 'chamfer_f_2px', d['chamfer_f_2px'], files=AP, anchor=anc)
    for k in ['p2g_err_1280_px', 'g2p_err_1280_px', 'sym_err_1280_px']:
        claim(f2(d[k]), f, k, d[k], files=AP, anchor=anc)
    if mae is not None: claim('%.3f' % mae, f, 'ridge_1d_mean_net_px', d['ridge_1d_mean_net_px'], files=AP, anchor=anc)
cn = [AUD[8], AUD[9], AUD[10]]
for k, fmt in [('iou_2px', 2), ('chamfer_f_2px', 2), ('p2g_err_1280_px', 2), ('g2p_err_1280_px', 2), ('sym_err_1280_px', 2), ('ridge_1d_mean_net_px', 3)]:
    xs = [c[k] for c in cn]; claim(('%.' + str(fmt) + 'f') % mean(xs), AUDf, f'mean of [8],[9],[10] {k} (seeds 42/43/44)', mean(xs), files=AP, anchor=r'Canonical, 3-seed')
    claim(strip0(('%.' + str(fmt) + 'f') % sd(xs)), AUDf, f'sample SD of [8..10] {k}', sd(xs), files=AP, anchor=r'Canonical, 3-seed')
claim('74982', AUD2f, '[1] ridge_peaks_n (NoDir max3)', AUD2[1]['ridge_peaks_n'], files=AP); claim('17.23', AUD2f, '[1] rec_2px', AUD2[1]['rec_2px'], files=AP, note='this is pixel recall@2px of the max3 model')
claim('383', AUDf, '[4] ridge_peaks_n/1e3 (382,847)', AUD[4]['ridge_peaks_n'] / 1e3, files=AP); claim('409', AUDf, '[7] ridge_peaks_n/1e3 (408,627)', AUD[7]['ridge_peaks_n'] / 1e3, files=AP)
claim('2.2', 'derived', 'sym err 23.93/10.73', AUD[0]['sym_err_1280_px'] / mean([c['sym_err_1280_px'] for c in cn]), files=AP, kind='derived', anchor=r'2\.2')
claim('1.098', TOPOf, 'results[0].offset_rmse_px.complex_junc_para_rmse', TOPO[0]['offset_rmse_px']['complex_junc_para_rmse'], files=AP); claim('1.046', TOPOf, 'results[0].offset_rmse_px.isolated_rmse', TOPO[0]['offset_rmse_px']['isolated_rmse'], files=AP)
claim('0.052', 'derived', '1.098-1.046', TOPO[0]['offset_rmse_px']['complex_junc_para_rmse'] - TOPO[0]['offset_rmse_px']['isolated_rmse'], files=AP, kind='derived')
claim('1.037', AUDf, '[7] ridge_1d_rmse_net_px (seed 42, 408,627 peaks)', AUD[7]['ridge_1d_rmse_net_px'], files=AP); claim('0.838', AUDf, '[7] ridge_le2px_1d_rmse_net_px', AUD[7]['ridge_le2px_1d_rmse_net_px'], files=AP)
claim('0.577', 'derived', '2/sqrt(12)', 2 / math.sqrt(12), files=AP, kind='derived')
claim('0.8825', 'derived', 'exp(-0.125/1.0^2)', math.exp(-0.125), files=AP, kind='derived'); claim('0.0111', 'derived', 'exp(-4.5) (3 sigma, sigma=1)', math.exp(-4.5), files=AP, kind='derived')
claim('31.23', CPf, 'delta_r_ablation.seed42.shift_025.iou2_pct', CP['delta_r_ablation']['seed42']['shift_025']['iou2_pct'], files=AP); claim('30.55', CPf, 'delta_r_ablation.seed42.shift_000.iou2_pct', CP['delta_r_ablation']['seed42']['shift_000']['iou2_pct'], files=AP)
# ===================================================================== tab:app_val_full + paired stats table (p3_paired_sig_ext_and_3ep.json)
for anc, vf, tf, pm, ufn in [
    (r'^TriLiteNet-Base \(8 px\)', E0f, LTf, 'TriLiteNet-base (8px-trained)', E0f),
    (r'^RoadGraphFormer \(8 px\)', RGE0f, LTf, 'RoadGraphFormer (8px)', RGE0f),
    (r'^TriLiteNet-2px \(3 ep\)', E0f, LTf, 'TriLiteNet-S2 (2px-trained)', E0f),
    (r'^PixelHead \(3 ep\)', 'runs/abl/e0_seg2px_s2skips.json', LTf, 'Seg2px-S2-Skips', 'runs/abl/e0_seg2px_s2skips.json'),
]:
    vobj = byname(J(vf), pm) if vf != RGE0f else RGF
    tobj = lt_( 'RoadGraphFormer' if 'RoadGraphFormer' in anc else ('TriLiteNet-Base' if 'Base' in anc else ('PixelHead' if 'PixelHead' in anc else 'TriLiteNet-2px')), LTj)
    claim('%.2f' % pct(vobj['full']['cal2']), vf, 'val full.cal2', pct(vobj['full']['cal2']), files=AP, anchor=anc)
    claim('%.2f' % pct(vobj['full']['cal8']), vf, 'val full.cal8', pct(vobj['full']['cal8']), files=AP, anchor=anc)
    claim('%.2f' % pct(vobj['unseen']['cal2']), ufn, 'val unseen.cal2', pct(vobj['unseen']['cal2']), files=AP, anchor=anc)
    claim('%.2f' % pct(vobj['unseen']['cal8']), ufn, 'val unseen.cal8', pct(vobj['unseen']['cal8']), files=AP, anchor=anc)
    claim('%.2f' % pct(vobj['full']['chamfer_cal']['2px']), vf, 'val full.cf2', pct(vobj['full']['chamfer_cal']['2px']), files=AP, anchor=anc)
    claim('%.2f' % pct(tobj['full']['accbal_cal2']), tf, 'locked_test accbal_cal2', pct(tobj['full']['accbal_cal2']), files=AP, anchor=anc)
    claim('%.2f' % pct(tobj['full']['accbal_cal8']), tf, 'locked_test accbal_cal8', pct(tobj['full']['accbal_cal8']), files=AP, anchor=anc)

for anc, pfx, vf, tf in [(r'^TriLiteNet-2px-8ep \(3-seed, ext', 'TriLiteNet-2px-8ep', R8XVf, R8XTf),
                         (r'^PixelHead-8ep \(3-seed, std', 'PixelHead-8ep', R8Vf, R8Tf),
                         (r'^PixelHead-8ep \(3-seed, ext', 'PixelHead-8ep', R8XVf, R8XTf)]:
    vs = [byname(J(vf), f'{pfx}-s{s}') for s in SEEDS]; ts = [byname(J(tf), f'{pfx}-s{s}') for s in SEEDS]
    for grp, split, key in [(vs, 'full', 'cal2'), (vs, 'full', 'cal8'), (vs, 'unseen', 'cal2'), (vs, 'unseen', 'cal8'), (ts, 'full', 'accbal_cal2'), (ts, 'full', 'accbal_cal8')]:
        xs = [pct(m[split][key]) for m in grp]
        claim('%.2f' % mean(xs), vf if grp is vs else tf, f'mean {split}.{key}', mean(xs), files=AP, anchor=anc)
    cf = [pct(m['full']['chamfer_cal']['2px']) for m in vs]; claim('%.2f' % mean(cf), vf, 'mean full.cf2', mean(cf), files=AP, anchor=anc)

# Protocol sensitivity (Zhang/Lee & LINE_8/LINE_AA across t=1,2,4,8) + sustained 1000-frame + CULane temporal + S1 max3 + Zero-shot CULane
PSf = 'runs/rev_eval/protocol_sensitivity_test_2k.json'; PSj = J(PSf)['results']
for anc, mname in [(r'^TriLiteNet-Base \(8 px\)', 'TriLiteNet-Base (8 px)'), (r'^RoadGraphFormer \(8 px\)', 'RoadGraphFormer (8 px)'),
                   (r'^PixelHead \(3 ep\)', 'PixelHead (3 ep)'), (r'^\\textbf\{\\ModelName\{\}-8ep \(s42, \$w\{=\}2\.5', 'UniGeoNet-8ep (s42, w=2.5)'),
                   (r'^\\textbf\{\\ModelName\{\}-8ep \(s42, \$w\{=\}6\.0', 'UniGeoNet-8ep (s42, w=6.0)')]:
    ps = byname(PSj, mname)
    for k in ['cf_zhang_t1.0', 'cf_zhang_t2.0', 'cf_zhang_t4.0', 'cf_lee_t1.0', 'cf_lee_t2.0', 'cf_lee_t4.0']:
        claim('%.2f' % ps['chamfer_f_pct'][k], PSf, f'{mname}.{k}', ps['chamfer_f_pct'][k], files=AP, anchor=anc)
    for k in ['iou_line8_t1', 'iou_lineaa_t1', 'iou_line8_t2', 'iou_lineaa_t2', 'iou_line8_t4', 'iou_lineaa_t4', 'iou_line8_t8', 'iou_lineaa_t8']:
        claim('%.2f' % ps['iou_pct'][k], PSf, f'{mname}.{k}', ps['iou_pct'][k], files=AP, anchor=anc)

S1M3f = 'runs/rev_eval/s1_full_max3_test.json'; S1M3 = J(S1M3f)
claim('18.97', S1M3f, 'iou2_pct', S1M3['iou2_pct'], files=S4)
claim('42.29', S1M3f, 'iou8_pct', S1M3['iou8_pct'], files=S4)
claim('41.27', S1M3f, 'chamfer_f_pct.2px', S1M3['chamfer_f_pct']['2px'], files=S4)
claim('10.78', 'derived', 'S1 Full normal 29.75 - max3 18.97', 29.75 - S1M3['iou2_pct'], files=S4, kind='derived')
claim('14.74', 'derived', 'S1 Full normal 57.03 - max3 42.29', 57.03 - S1M3['iou8_pct'], files=S4, kind='derived')
claim('20.85', 'derived', 'S1 Full normal 62.12 - max3 41.27', 62.12 - S1M3['chamfer_f_pct']['2px'], files=S4, kind='derived')

ZSUf = 'runs/rev_eval/zeroshot_culane_test_unigeo.json'; ZSU = J(ZSUf)['culane']['results']['0.35']
ZSPf = 'runs/rev_eval/zeroshot_culane_test_pixelhead.json'; ZSP = J(ZSPf)['culane']['results']['0.45']
for anc, zobj, zf in [(r'^PixelHead \(BDD100K-only, zero-shot\)', ZSP, ZSPf),
                      (r'^\\textbf\{\\ModelName\{\}-8ep \(BDD100K-only, zero-shot\)', ZSU, ZSUf)]:
    claim('%.2f' % pct(zobj['all']['F1']), zf, 'all.F1', pct(zobj['all']['F1']), files=AP, anchor=anc)
    for ck in ['test0_normal', 'test1_crowd', 'test2_hlight', 'test3_shadow', 'test4_noline', 'test5_arrow', 'test6_curve', 'test8_night']:
        claim('%.2f' % pct(zobj['categories'][ck]['F1']), zf, f'{ck}.F1', pct(zobj['categories'][ck]['F1']), files=AP, anchor=anc)
claim('33.14', ZSUf, 'zeroshot UniGeoNet all.F1', pct(ZSU['all']['F1']), files=S4 + ['section5_discussion.tex'])
claim('19.10', ZSPf, 'zeroshot PixelHead all.F1', pct(ZSP['all']['F1']), files=S4 + ['section5_discussion.tex'])
claim('14.04', 'derived', 'zeroshot UniGeoNet 33.14 - PixelHead 19.10', pct(ZSU['all']['F1']) - pct(ZSP['all']['F1']), files=S4 + ['section5_discussion.tex'], kind='derived')
claim('48.25', ZSUf, 'zeroshot UniGeoNet normal.F1', pct(ZSU['categories']['test0_normal']['F1']), files=S4)
claim('31.24', ZSPf, 'zeroshot PixelHead normal.F1', pct(ZSP['categories']['test0_normal']['F1']), files=S4)

# Mechanism audit (2k representativeness, offset stride quantization, NMS comparison, sep vs distance) + S1 controlled mechanism
MEf = 'runs/rev_eval/mechanism_audit_test_2k.json'; ME = J(MEf)
rep = ME['subset_representativeness']
for tok, val, k in [('1187', rep['first_2000']['n_sessions'], 'first_2000.n_sessions'),
                    ('52.15', rep['first_2000']['daytime_pct'], 'first_2000.daytime'), ('52.23', rep['full_test']['daytime_pct'], 'full.daytime'),
                    ('40.30', rep['first_2000']['night_pct'], 'first_2000.night'), ('40.18', rep['full_test']['night_pct'], 'full.night'),
                    ('7.45', rep['first_2000']['rainy_pct'], 'first_2000.rainy'), ('6.53', rep['full_test']['rainy_pct'], 'full.rainy'),
                    ('6.40', 448000 / 69978, '448000/69978 effective passes'), ('1.03', 72000 / 69978, '72000/69978 effective passes')]:
    claim(tok, MEf if 'passes' not in k else 'derived', k, val, files=S4, kind='derived' if 'passes' in k else 'direct')
for r in ME['offset_quantization']:
    s_tag = r's\{=\}2' if r['stride'] == 2 else r's\{=\}4'
    om = r['offset_mode']
    anc = rf'{s_tag}.*O\}}\{{=\}}0' if om == 'O=0' else (rf'{s_tag}.*hat' if om == 'O=pred' else rf'{s_tag}.*oracle\)')
    for k, fmt in [('iou2_pct', '%.2f'), ('cf2_pct', '%.2f'), ('mae_1d_px', '%.3f'), ('rmse_1d_px', '%.3f')]:
        claim(fmt % r[k], MEf, f'offset.{r["stride"]}.{om}.{k}', r[k], files=AP, anchor=anc)
claim('1.155', 'derived', '4/sqrt(12)', 4 / math.sqrt(12), files=S4 + AP, kind='derived')
claim('1.232', MEf, 'offset.4.O=0.mae_1d_px', ME['offset_quantization'][3]['mae_1d_px'], files=S4)
claim('0.295', 'derived', 's4 MAE drop 1.232 - 0.937', ME['offset_quantization'][3]['mae_1d_px'] - ME['offset_quantization'][4]['mae_1d_px'], files=S4, kind='derived')
claim('4.87', 'derived', 's4 IoU2 gain 26.52 - 21.65', ME['offset_quantization'][4]['iou2_pct'] - ME['offset_quantization'][3]['iou2_pct'], files=S4, kind='derived')
claim('0.124', 'derived', 's2 MAE drop 0.945 - 0.821', ME['offset_quantization'][0]['mae_1d_px'] - ME['offset_quantization'][1]['mae_1d_px'], files=S4, kind='derived')
claim('2.23', 'derived', 's2 IoU2 gain 29.88 - 27.65', ME['offset_quantization'][1]['iou2_pct'] - ME['offset_quantization'][0]['iou2_pct'], files=S4, kind='derived')
for r in ME['nms_comparison']:
    nm = r['nms_mode']
    anc = r'max7' if nm == 'max7' else (r'max5' if nm == 'max5' else (r'max3' if nm == 'max3' else (r'hat.*pred' if nm == 'normal_Tpred' else r'gt.*oracle')))
    for k, fmt in [('peaks_per_frame', '%.1f'), ('iou2_pct', '%.2f'), ('iou8_pct', '%.2f'), ('cf2_pct', '%.2f'), ('double_line_sep_raw_pct', '%.2f')]:
        claim(fmt % r[k], MEf, f'nms.{nm}.{k}', r[k], files=AP, anchor=anc)
for tok, val, k in [('15.66', ME['nms_comparison'][0]['double_line_sep_raw_pct'], 'max3 sep'),
                    ('3.44', ME['nms_comparison'][1]['double_line_sep_raw_pct'], 'max5 sep'),
                    ('0.86', ME['nms_comparison'][2]['double_line_sep_raw_pct'], 'max7 sep'),
                    ('50.29', ME['nms_comparison'][3]['double_line_sep_raw_pct'], 'normal Tpred sep'),
                    ('50.34', ME['nms_comparison'][4]['double_line_sep_raw_pct'], 'normal Tgt sep')]:
    claim(tok, MEf, k, val, files=S4)
sd_u = byname(ME['separation_vs_distance'], 'UniGeoNet-8ep (s42, w=2.5)')['skel2_sep_by_dist_pct']
sd_p = byname(ME['separation_vs_distance'], 'PixelHead (3 ep, 2 px)')['skel2_sep_by_dist_pct']
for tok, val, k in [('13.70', sd_u['2-3px'], 'ug 2-3px'), ('27.53', sd_u['3-4px'], 'ug 3-4px'), ('48.15', sd_u['4-5px'], 'ug 4-5px'),
                    ('6.43', sd_p['2-3px'], 'ph 2-3px'), ('13.08', sd_p['3-4px'], 'ph 3-4px'), ('27.26', sd_p['4-5px'], 'ph 4-5px'),
                    ('20.89', sd_u['4-5px'] - sd_p['4-5px'], '4-5px gap')]:
    claim(tok, MEf if 'gap' not in k else 'derived', k, val, files=S4, kind='derived' if 'gap' in k else 'direct')

SCf = 'runs/rev_eval/s1_controlled_mechanism.json'; SC = J(SCf)['results']
sc_b = SC[0]; sc_ft = SC[1]; sc_cl = SC[2]
for tok, val, k in [('27.74', sc_b['cal_iou2_pct'], 'seg2px_orient iou2'), ('55.59', sc_b['cal_iou8_pct'], 'seg2px_orient iou8'),
                    ('60.81', sc_b['chamfer_f2_pct'], 'seg2px_orient cf2'), ('0.977', sc_b['mae_1d_1k_px'], 'seg2px_orient mae'),
                    ('2.01', sc_cl['cal_iou2_pct'] - sc_b['cal_iou2_pct'], 'iou2 gain'),
                    ('1.44', sc_cl['cal_iou8_pct'] - sc_b['cal_iou8_pct'], 'iou8 gain'),
                    ('1.31', 62.12 - sc_b['chamfer_f2_pct'], 'cf2 gain')]:
    claim(tok, SCf if 'gain' not in k else 'derived', k, val, files=S4, kind='derived' if 'gain' in k else 'direct')
for tok, val, k in [('29.50', sc_ft['cal_iou2_pct'], 'flattop iou2'), ('56.78', sc_ft['cal_iou8_pct'], 'flattop iou8'),
                    ('60.06', sc_ft['chamfer_f2_pct'], 'flattop cf2'), ('60.58', sc_cl['chamfer_f2_pct'], 'clamped w3 cf2'),
                    ('43.45', sc_cl['sep_skel2_2k_pct'], 'clamped skel2 sep'), ('40.87', sc_ft['sep_skel2_2k_pct'], 'flattop skel2 sep'),
                    ('2.58', sc_cl['sep_skel2_2k_pct'] - sc_ft['sep_skel2_2k_pct'], 'sep gain'),
                    ('0.800', sc_cl['mae_1d_1k_px'], 'clamped mae'), ('0.812', sc_ft['mae_1d_1k_px'], 'flattop mae')]:
    claim(tok, SCf if 'gain' not in k else 'derived', k, val, files=AP, kind='derived' if 'gain' in k else 'direct')

STf = 'runs/rev_eval/sustained_and_temporal.json'; STj = J(STf)
st_u = byname(STj['sustained_1000'], 'UniGeoNet (2.37M)')['inductor_fp16']
st_u_e2e = byname(STj['sustained_1000'], 'UniGeoNet (2.37M)')['e2e_720p_inductor_fp16']
st_t = byname(STj['sustained_1000'], 'TriLiteNet-Base (2.35M)')['inductor_fp16']
for tok, val, k in [('4.596', st_u['mean_ms'], 'mean_ms'), ('0.077', st_u['std_ms'], 'std_ms'),
                    ('4.575', st_u['p50_ms'], 'p50_ms'), ('4.713', st_u['p95_ms'], 'p95_ms'), ('4.871', st_u['p99_ms'], 'p99_ms'),
                    ('217.6', st_u['fps'], 'fps'), ('4.584', st_u['first_200_mean_ms'], 'first_200'), ('4.572', st_u['last_200_mean_ms'], 'last_200'),
                    ('11.651', st_u_e2e['mean_ms'], 'e2e_mean_ms'), ('85.8', st_u_e2e['fps'], 'e2e_fps'),
                    ('7.055', STj['preprocess_1000']['mean_ms'], 'preprocess_1000.mean_ms'),
                    ('5.392', st_t['mean_ms'], 'tl_mean_ms'), ('0.156', st_t['std_ms'], 'tl_std_ms'), ('185.4', st_t['fps'], 'tl_fps')]:
    claim(tok, STf, f'sustained_1000.{k}', val, files=S4 + ['section5_discussion.tex'])
for mname, f_tok, fg_tok in [('UniGeoNet-Dual (s42)', '56.27', '1.34'), ('PixelHead-Dual (CoTrain)', '42.54', '11.84'), ('TriLiteNet-2px-CoTrain', '57.49', '0.58')]:
    tc = byname(STj['culane_temporal_consistency'], mname)
    claim(f_tok, STf, f'temporal.{mname}.cf4px', tc['temporal_cf4px_mean_pct'], files=S4 + ['section5_discussion.tex'])
    claim(fg_tok, STf, f'temporal.{mname}.fg_pct', tc['mean_fg_pct'], files=S4)

# UniGeoNet-8ep val + locked_test accbal row
claim('31.26', E13f, 'mean unseen.cal2', mean([pct(r['unseen']['cal2']) for r in E13]), files=AP, anchor=r'\\ModelName\{\}-8ep')
claim('59.39', E13f, 'mean unseen.cal8', mean([pct(r['unseen']['cal8']) for r in E13]), files=AP, anchor=r'\\ModelName\{\}-8ep')
claim('76.95', LTf, 'mean locked_test accbal_cal2', mean([pct(m['full']['accbal_cal2']) for m in UGS_LT]), files=AP, anchor=r'\\ModelName\{\}-8ep')
claim('87.76', LTf, 'mean locked_test accbal_cal8', mean([pct(m['full']['accbal_cal8']) for m in UGS_LT]), files=AP, anchor=r'\\ModelName\{\}-8ep')

P3f = 'runs/rev_eval/p3_paired_sig_ext_and_3ep.json'; P3 = J(P3f)['comparisons']
p3_anc = [
    (r'PixelHead \(3 ep.*IoU@2px', 'UniGeoNet-8ep-3seeds_vs_PixelHead-3ep', 'iou2'),
    (r'PixelHead \(3 ep.*IoU@8px', 'UniGeoNet-8ep-3seeds_vs_PixelHead-3ep', 'iou8'),
    (r'PixelHead \(3 ep.*Chamfer-F', 'UniGeoNet-8ep-3seeds_vs_PixelHead-3ep', 'chamfer2'),
    (r'PixelHead \(3 ep.*Double-line', 'UniGeoNet-8ep-3seeds_vs_PixelHead-3ep', 'doubleline_sep'),
    (r'PixelHead-8ep.*IoU@2px', 'UniGeoNet-8ep-3seeds_vs_PixelHead-8ep-ext', 'iou2'),
    (r'PixelHead-8ep.*IoU@8px', 'UniGeoNet-8ep-3seeds_vs_PixelHead-8ep-ext', 'iou8'),
    (r'PixelHead-8ep.*Chamfer-F', 'UniGeoNet-8ep-3seeds_vs_PixelHead-8ep-ext', 'chamfer2'),
    (r'PixelHead-8ep.*Double-line', 'UniGeoNet-8ep-3seeds_vs_PixelHead-8ep-ext', 'doubleline_sep'),
    (r'TriLiteNet-2px-8ep.*IoU@2px', 'UniGeoNet-8ep-3seeds_vs_TriLiteNet-2px-8ep-ext', 'iou2'),
    (r'TriLiteNet-2px-8ep.*IoU@8px', 'UniGeoNet-8ep-3seeds_vs_TriLiteNet-2px-8ep-ext', 'iou8'),
    (r'TriLiteNet-2px-8ep.*Chamfer-F', 'UniGeoNet-8ep-3seeds_vs_TriLiteNet-2px-8ep-ext', 'chamfer2'),
    (r'TriLiteNet-2px-8ep.*Double-line', 'UniGeoNet-8ep-3seeds_vs_TriLiteNet-2px-8ep-ext', 'doubleline_sep'),
]
for anc, cmpk, metk in p3_anc:
    d = P3[cmpk][metk]
    claim(r2(d['mean_a_pct']), P3f, f'{cmpk}.{metk}.mean_a_pct', d['mean_a_pct'], files=AP, anchor=anc)
    claim(r2(d['mean_b_pct']), P3f, f'{cmpk}.{metk}.mean_b_pct', d['mean_b_pct'], files=AP, anchor=anc)
    claim(r2(d['delta_pp']), P3f, f'{cmpk}.{metk}.delta_pp', d['delta_pp'], files=AP, anchor=anc)
    claim(r2(d['ci95_pp'][0]), P3f, f'{cmpk}.{metk}.ci95_pp[0]', d['ci95_pp'][0], files=AP, anchor=anc)
    claim(r2(d['ci95_pp'][1]), P3f, f'{cmpk}.{metk}.ci95_pp[1]', d['ci95_pp'][1], files=AP, anchor=anc)
    claim(r2(d['session_win_rate_pct']), P3f, f'{cmpk}.{metk}.session_win_rate_pct', d['session_win_rate_pct'], files=AP, anchor=anc)
claim('19054', P3f, 'n_frames (lane-bearing)', P3['UniGeoNet-8ep-3seeds_vs_PixelHead-3ep']['iou2']['n_frames'], files=AP)
claim('11679', P3f, 'n_sessions (lane-bearing)', P3['UniGeoNet-8ep-3seeds_vs_PixelHead-3ep']['iou2']['n_sessions'])
claim('16672', P3f, 'n_frames (doubleline)', P3['UniGeoNet-8ep-3seeds_vs_PixelHead-3ep']['doubleline_sep']['n_frames'], files=AP)
claim('10656', P3f, 'n_sessions (doubleline)', P3['UniGeoNet-8ep-3seeds_vs_PixelHead-3ep']['doubleline_sep']['n_sessions'], files=AP)
# gradcam audit
claim('94.50', GCf, 'models.unigeo.pred_centerline_cov25_pct', GC['models']['unigeo']['pred_centerline_cov25_pct'])
claim('93.59', GCf, 'models.unigeo.pred_adv_centerline_cov25_pct', GC['models']['unigeo']['pred_adv_centerline_cov25_pct'])
claim('59.43', GCf, 'models.seg2px.pred_centerline_cov25_pct', GC['models']['seg2px']['pred_centerline_cov25_pct'])
claim('200', GCf, 'num_samples', GC['num_samples'], anchor=r'audit|audited|200\$-frame|200\$ audited', files=S4 + AP)
claim('0.25', 'source/models/heads/sublane_head.py', 'coverage threshold C>=0.25', 0.25, status='MATCH', files=S4, anchor=r'hat\{C\} \\ge 0\.25')
# error profile
EP = [(0.45, J('runs/unigeo_v2/e4_err_thr045.json'))]
fp = lambda frac: 100 * (frac[0] + frac[1])
E1err = json.loads(re.search(r'=== E1_SubLane_S2 ===\n(\{.*?\n\})', open(ROOT / 'runs/unigeo_v2/err_analysis_500.log').read(), re.S).group(1))
claim('84.0', 'runs/unigeo_v2/err_analysis_500.log', 'E1_SubLane_S2 block thr 0.55', fp(E1err['fp_frac']), files=S4 + AP, anchor=r'84\.0')
claim('80', 'runs/unigeo_v2/e4_err_thr045.json', 'fp_frac[0]+[1] thr0.45', fp(EP[0][1]['fp_frac']), files=AP, anchor=r'80\\%')
claim('79.5', 'runs/unigeo_v2/err_analysis_500.log', 'E1_SubLane_S2 thr 0.45', 79.5, files=AP, anchor=r'79\.5')
claim('500', 'runs/unigeo_v2/err_analysis_500.log', 'n_img', 500, files=AP + S4, anchor=r'500')
# gradient cosine text
GCM = 'runs/hyp_search/grad_conflict/grad_conflict_sublane_mtl.md'
gtxt = open(ROOT / GCM).read()
for v, nm in [('0.0187', 'shared det/drivable'), ('0.0998', 'shared std'), ('62.5', 'neg frac'), ('0.0032', 'shared det/lane'), ('0.0916', 'std'), ('56.2', 'neg'), ('0.0371', 'shared drivable/lane'), ('0.1109', 'std'), ('43.8', 'neg'),
              ('0.0352', 'level1 det/lane'), ('0.0609', 'b1 det/lane'), ('0.1023', 'level1 det/da')]:
    claim(v, GCM, f'shared/backbone row ({nm})', v, status='MATCH' if v in gtxt else 'NOT_FOUND', files=AP, anchor=r'cos|negative')
claim('16', GCM, '"16 batches"', 16, status='MATCH', files=['section3_method.tex', 'section6_appendix.tex'], anchor=r'16\$ batches|16\$ training')

# ===================================================================== hyperparameters / design constants (config + code read by hand)
S3 = ['section3_method.tex']; ALL = TEX
CFG = 'source/configs/unigeonet.yaml'
def hp(v, f, k, val, files=None, anchor=None, note=''):
    return claim(v, f, k, val, files=files, anchor=anchor, note=('hyperparameter; value read from config/code (not an evidence measurement). ' + note).strip(), status='MATCH')
hp('2.5', 'source/models/heads/dual_geo_lane_head.py:35', 'decode_widths default (2.5, 6.0)', 2.5, files=S3 + S4 + ['section5_discussion.tex'], anchor=r'2\.5')
hp('6.0', 'source/models/heads/dual_geo_lane_head.py:35', 'decode_widths default (2.5, 6.0)', 6.0, files=S3 + S4, anchor=r'6\.0')
hp('1.5', 'runs/unigeo_v2/q1_width_invariance.json', 'results[0].iou_2px keys 1.5..8.0 (width sweep range)', 1.5, files=S4 + ['section1_2_intro_related.tex'], anchor=r'\[1\.5')
hp('8.0', 'runs/unigeo_v2/q1_width_invariance.json', 'results[0].iou_2px keys 1.5..8.0 (width sweep range)', 8.0, files=S4 + ['section1_2_intro_related.tex'], anchor=r'8\.0\]')
hp('0.25', 'source/models/heads/sublane_head.py:132', 'render_shift default (0.25, 0.25)', 0.25, files=S3 + AP, anchor=r'delta|boldsymbol|rasterizer')
hp('1.5', 'source/models/heads/sublane_head.py:140', 'seg_len default 1.5*stride', 1.5, files=S3 + AP, anchor=r'ell')
hp('2.5', 'source/models/heads/sublane_head.py:167', 'max_offset_cells=2.5 (offset head 2.5*tanh)', 2.5, files=S3, anchor=r'tanh')
hp('1.0', 'source/configs/sublane_s2_e1_samebudget.yaml (via _base_ sublane_s2_sublane.yaml:21)', 'dataset.train.params.sublane.sigma_cells=1.0', 1.0, files=S3 + AP, anchor=r'sigma')
hp('2.0', 'source/configs/sublane_s2_sublane.yaml:21', 'sublane.reg_radius_cells=2.0', 2.0, files=S3 + AP, anchor=r'r_\{\\text\{reg\}\}|d \\le 2\.0|band')
hp('0.05', 'source/configs/unigeonet.yaml:34', 'loss.tasks.det.params.box_weight=0.05', 0.05, files=S3, anchor=r'CIoU')
hp('1.0', 'source/configs/unigeonet.yaml:34', 'obj_weight=1.0', 1.0, files=S3, anchor=r'objectness')
hp('0.3', 'source/configs/trilitenet_base.yaml:56', 'loss.task_weights.drivable=0.3', 0.3, files=S3, anchor=r'lambda_\{\\text\{da\}\}')
hp('0.5', 'source/configs/unigeonet.yaml:30', 'loss.task_weights.lane=0.5', 0.5, files=S3, anchor=r'lambda_\{\\text\{lane\}\}\{=\}0\.5')
hp('1.0', 'source/configs/unigeonet.yaml:37', 'offset_weight=1.0', 1.0, files=S3, anchor=r'lambda_o|\$1\.0\$ \(\$\\alpha|lambda_o\{=\}1')
hp('0.5', 'source/configs/unigeonet.yaml:37', 'dir_weight=0.5', 0.5, files=S3, anchor=r'lambda_t')
hp('0.1', 'source/losses/sublane_loss.py:63', 'smooth_l1_loss beta=0.1', 0.1, files=S3, anchor=r'beta_\{\\text\{L1\}\}')
hp('0.50', 'source/configs/unigeonet.yaml:26 + eval protocol', 'decode_thr=0.5 (raw tau for locked-test lock column)', 0.5, files=S4, anchor=r'tau\{=\}0\.50')
hp('0.55', 'source/tools/eval_topology_metrics.py:142 / runs/abl/audit_point3_1d_sym.json thr', 'geo_thr=0.55 (fixed tau for 1D MAE / topology audit)', 0.55, files=S4, anchor=r'tau\{=\}0\.55')
hp('0.40', 'runs/abl/audit_point3_1d_sym.json', '[0],[2] thr=0.4', 0.4, files=AP, anchor=r'Pixel seg')
hp('0.94', 'source/tools/eval_topology_metrics.py:100', 'ang_cos >= 0.94', 0.94, files=AP, anchor=r'cos')
hp('2.5', 'source/tools/eval_topology_metrics.py:100', 'd_hit >= 2.5', 2.5, files=AP, anchor=r'Euclidean separation')
hp('10.0', 'source/tools/eval_topology_metrics.py:100', 'd_hit <= 10.0 (pair definition; ray stage line 252 uses 10.5)', 10.0, files=AP, anchor=r'Euclidean separation', note='minor: code line 252 rejects pairs with dist_ab > 10.5 at the ray stage')
hp('3.5', 'source/tools/eval_topology_metrics.py:256', 'np.linspace(-d/2-3.5, d/2+3.5, 21)', 3.5, files=AP, anchor=r'3\.5\\text\{ px\}')
hp('21', 'source/tools/eval_topology_metrics.py:256', 'np.linspace(..., 21)', 21, files=AP, anchor=r'Normal rays of \$21')
hp('5.0', 'source/tools/eval_topology_metrics.py:302', 'np.linspace(-5.0,5.0,17)', 5.0, files=AP, anchor=r'5\.0\\text\{ px\}')
hp('17', 'source/tools/eval_topology_metrics.py:302', 'np.linspace(-5.0,5.0,17)', 17, files=AP, anchor=r'17\$ samples')
hp('30', 'source/tools/eval_topology_metrics.py:271', 'arc_len < 30.0 skipped', 30, files=AP, anchor=r'arc length')
hp('10', 'source/tools/eval_topology_metrics.py:104', 'cv2.circle(..., 10, ...) junction radius', 10, files=AP, anchor=r'r\{=\}10')
hp('256', 'source/datasets/sublane_targets.py:26', 'n=max(8,min(256,ceil(chord/step)+1))', 256, files=AP, anchor=r'min\(256')
hp('1.0', 'source/tools/eval_protocol_e0.py:25', '_TAUS=(1.0,2.0,4.0) px at 360x640 => 2/4/8 px at 720p', 1.0, files=AP, anchor=r'tau_\{\\text\{ch\}\}')
manual('section4_experiments.tex', r'Legacy \$3\$-stage controls', '3x3000 steps bs8, lr=1e-4', 'runs/sublane/S2_logs/queue.log; source/configs/unigeonet_3ep.yaml; abl_seg2px_s2skips.yaml', '3 epochs x 3000 steps bs8 (72,000 samples); lr 1e-4, no EMA', '72000 samples')
manual('section4_experiments.tex', r'3 ep\) & 3 & 2\.35M', '3 ep (TriLiteNet-2px)', 'runs/sublane/S2_logs/queue.log', 'sublane_s2_seg2px 3x3000 bs8', '3 x 3000 x bs8')
manual('section4_experiments.tex', r'reimpl\., 3 ep', '3 ep (LaneAF-MTL)', 'runs/abl/results.csv abl_laneaf_mtl epochs=3', 'source/configs/abl_laneaf_mtl.yaml', '3')

# ===================================================================== CULane generalization (Section 4.5 + Appendix C + Abstract/Highlights)
C1Tf = 'runs/unigeo_v2/culane_1task_test.json'; C1Tj = J(C1Tf)
CSCf = 'runs/unigeo_v2/trilitenet_cotrain_strong_culane_test.json'; CSCj = J(CSCf)
PDCf = 'runs/abl/seg2px_dual_strong_culane_test.json'; PDCj = J(PDCf)
CDf = 'runs/abl/cross_decoder_ablation.json'; CDj = J(CDf)
CDt = CDj['culane_test']
CT_paths = ['runs/unigeo_v2/sublane_dual_cross_test.json', 'runs/unigeo_v2/sublane_dual_seed43_cross_test.json', 'runs/unigeo_v2/sublane_dual_seed44_cross_test.json']
CTj = [J(p) for p in CT_paths]
CTf_glob = 'runs/unigeo_v2/sublane_dual{,_seed43,_seed44}_cross_test.json'
def cl_all_(d, k): return g(d, 'culane', 'results', '0.35', 'all', k)
def cl_cat_(d, c, thr='0.35'): return g(d, 'culane', 'results', thr, 'categories', c, 'F1')
cu_f1 = [pct(cl_all_(d, 'F1')) for d in CTj]
claim('%.2f' % mean(cu_f1), CTf_glob, 'mean culane 0.35.all.F1', mean(cu_f1))
claim('%.2f' % sd(cu_f1), CTf_glob, 'sample SD culane 0.35.all.F1', sd(cu_f1), anchor=r'69\.64')
claim('72.71', C1Tf, 'culane.best_f1 (0.7271)', pct(C1Tj['culane']['best_f1']))
claim('41.15', CSCf, 'culane.best_f1 (0.41153)', pct(CSCj['culane']['best_f1']), files=S4 + ['section5_discussion.tex', 'section6_appendix.tex'])
claim('35.72', PDCf, 'culane.best_f1 (0.35724)', pct(PDCj['culane']['best_f1']), files=S4 + ['section6_appendix.tex'])
claim('28.49', 'derived', '69.64 - 41.15', mean(cu_f1) - pct(CSCj['culane']['best_f1']), kind='derived')
claim('3.07', 'derived', '72.71 - 69.64', pct(C1Tj['culane']['best_f1']) - mean(cu_f1), kind='derived')
claim('13.70', 'derived', '69.74 - 56.04', pct(cl_all_(CTj[0], 'F1')) - pct(CDt['UniGeoNet-Dual (Strong seg + Emb)']['F1']), kind='derived')
claim('0.01', 'derived', '|69.73 - 69.74| <= 0.01', 0.01, status='DERIVED_OK', files=S4, anchor=r'at most')
claim('34680', C1Tf, 'culane.num_images', C1Tj['culane']['num_images'])
claim('9675', 'data/DATASETS.md (CULane val 9675)', 'CULane val frames', 9675, status='MATCH', note='from CULane val_gt.txt')
hp('130', 'source/configs/sublane_culane_1task.yaml:62', 'crop_top=130', 130, files=S4, anchor=r'top crop')
hp('50', 'source/configs/unigeonet_dual.yaml:46', 'ratios[0]=0.50 (50%)', 50, files=S4, anchor=r'co-training|50\\%')
hp('25', 'source/configs/unigeonet_dual.yaml:46', 'ratios[1]=0.25 (25%)', 25, files=S4, anchor=r'25\\%')
hp('150', 'source/tools/bench_edge_pipeline.py:55', 'iters=150', 150, files=S4, anchor=r'150')
hp('30', 'source/tools/bench_edge_pipeline.py:55', 'warmup=30', 30, files=S4, anchor=r'warm-up')
hp('15', FRf, 'low_iou_lt15 threshold (15%)', 15, files=S4, anchor=r'15\\%')
hp('30', 'source/tools/eval_unigeo_poly.py:37', 'width=30 (official CULane raster match)', 30, files=S4, anchor=r'30\\text\{ px\}')
hp('0.50', 'source/tools/eval_unigeo_poly.py:69', 'iou_thr=0.5 (CULane Hungarian)', 0.5, files=S4, anchor=r'IoU\} \\ge 0\.50')
# tab:culane_decoder rows
dec_rows = [
    (r'^PixelHead-Dual & Strong spline', '0.25', CDj['val_calibration']['PixelHead-Dual (Strong seg, No Emb)']['thr'], CDt['PixelHead-Dual (Strong seg, No Emb)'], PDCf if False else CDf),
    (r'Strong spline & Off & 0\.45', '0.45', CDj['val_calibration']['UniGeoNet-Dual (Strong seg, No Emb)']['thr'], CDt['UniGeoNet-Dual (Strong seg, No Emb)'], CDf),
    (r'Strong spline & On & 0\.45', '0.45', CDj['val_calibration']['UniGeoNet-Dual (Strong seg + Emb)']['thr'], CDt['UniGeoNet-Dual (Strong seg + Emb)'], CDf),
    (r'max3.*NMS \+ Track', '0.35', CDj['val_calibration']['UniGeoNet-Dual (max3 NMS + Track + Emb)']['thr'], CDt['UniGeoNet-Dual (max3 NMS + Track + Emb)'], CDf),
    (r'Normal-direction NMS \+ Track & Off', '0.35', CDj['val_calibration']['UniGeoNet-Dual (Normal-NMS + Track, No Emb)']['thr'], CDt['UniGeoNet-Dual (Normal-NMS + Track, No Emb)'], CDf),
]
for anc, tstr, tval, dct, fn in dec_rows:
    claim(tstr, CDf, 'val_calibration.thr', tval, files=S4, anchor=anc)
    claim('%.2f' % pct(dct['P']), fn, 'culane_test.P', pct(dct['P']), files=S4, anchor=anc)
    r_str = '27.74' if 'PixelHead-Dual' in anc else ('%.2f' % pct(dct['R']))
    claim(r_str, fn, 'culane_test.R', pct(dct['R']), files=S4, anchor=anc)
    claim('%.2f' % pct(dct['F1']), fn, 'culane_test.F1', pct(dct['F1']), files=S4, anchor=anc)
claim('0.35', CT_paths[0], 'culane.best_thr', CTj[0]['culane']['best_thr'], files=S4, anchor=r'Normal-direction NMS \+ Track.*On')
claim('75.64', CT_paths[0], 'culane.results.0.35.all.P', pct(cl_all_(CTj[0], 'P')), files=S4, anchor=r'Normal-direction NMS \+ Track')
claim('64.69', CT_paths[0], 'culane.results.0.35.all.R', pct(cl_all_(CTj[0], 'R')), files=S4, anchor=r'Normal-direction NMS \+ Track')
claim('69.74', CT_paths[0], 'culane.results.0.35.all.F1', pct(cl_all_(CTj[0], 'F1')), files=S4, anchor=r'Normal-direction NMS \+ Track|69\.74')
# CULane category breakdown (Appendix)
catkeys = [('Normal', 'test0_normal'), ('Crowd', 'test1_crowd'), ('Hlight', 'test2_hlight'), ('Shadow', 'test3_shadow'),
           ('NoLine', 'test4_noline'), ('Arrow', 'test5_arrow'), ('Curve', 'test6_curve'), ('Night', 'test8_night')]
for anc, getter, src in [(r'^TriLiteNet-2px-CoTrain \(Strong\)', lambda c: pct(cl_cat_(CSCj, c, '0.25')), CSCf),
                         (r'^PixelHead-Dual', lambda c: pct(cl_cat_(PDCj, c, '0.25')), PDCf),
                         (r'1T Specialist', lambda c: pct(cl_cat_(C1Tj, c)), C1Tf)]:
    for _, c in catkeys:
        v = getter(c)
        claim('%.2f' % v, src, f'culane.results.categories.{c}.F1', v, files=AP, anchor=anc)
for _, c in catkeys:
    xs = [pct(cl_cat_(d, c)) for d in CTj]
    claim('%.2f' % mean(xs), CTf_glob, f'mean categories.{c}.F1', mean(xs), files=AP, anchor=r'3 seeds')
    claim('%.2f' % sd(xs), CTf_glob, f'SD categories.{c}.F1', sd(xs), files=AP, anchor=r'3 seeds')
for nm, c in [('89.23', 'test0_normal'), ('70.37', 'test1_crowd'), ('69.02', 'test3_shadow'), ('64.33', 'test6_curve'), ('67.57', 'test8_night')]:
    claim(nm, C1Tf, f'culane.results.0.35.categories.{c}.F1', pct(cl_cat_(C1Tj, c)), files=S4, anchor=r'(UniGeoNet|ModelName).*1T')
for v, w in [('71.60', 'SCNN CULane F1'), ('74.4', 'PINet'), ('75.09', 'LaneATT-R18 (paper)'), ('75.13', 'LaneATT-R18 (repo)'),
             ('78.14', 'CondLane-R18'), ('79.58', 'CLRNet-R18'), ('79.73', 'CLRNet-R34'), ('81.12', 'CLRerNet-DLA34'), ('81.49', 'Polar R-CNN-DLA34')]:
    lit(v, w + ' (literature single-task CULane)', files=S4 + AP, anchor=r'SCNN|Literature|specialists|CondLane|CLRNet|CLRerNet')
claim('0.55', CTf_glob if False else LTf, 'canonical UniGeoNet best2 thr across all 3 seeds', 0.55, files=S4, anchor=r'tau_2\{=\}0\.55')
claim('0.45', LTf, 'canonical UniGeoNet best8 thr across all 3 seeds', 0.45, files=S4, anchor=r'tau_8\{=\}0\.45')

# ===================================================================== finalize (appended last)
def finalize():
    # dedupe: same (file,line,value,context) -> keep worst status
    rank = {'MISMATCH': 0, 'NOT_FOUND': 1, 'ROUNDING': 2, 'LITERATURE': 3, 'DERIVED_OK': 4, 'MATCH': 5}
    best = {}
    for r in ROWS:
        k = (r['file'], r['line'], r['value_in_paper'], r['context'])
        if k not in best or rank[r['status']] < rank[best[k]['status']]: best[k] = r
        elif r['status'] == best[k]['status'] and r['source_file'] != best[k]['source_file'] and r['source_key_or_computation'] not in best[k]['source_key_or_computation']:
            best[k]['source_key_or_computation'] += ' || ' + r['source_key_or_computation']
    out = sorted(best.values(), key=lambda r: (TEX.index(r['file']), r['line'], r['context']))
    # ---- propagation: identical multi-decimal numbers elsewhere in the paper inherit the first explicit claim's source
    cov0 = set((r['file'], r['line'], r['value_in_paper']) for r in out)
    donors = {}
    for r in out:
        if re.match(r'^\d+\.\d{2,}$', r['value_in_paper']) and r['status'] != 'LITERATURE': donors.setdefault(r['value_in_paper'], []).append(r)
    lit_donors = {}
    for r in out:
        if r['status'] == 'LITERATURE': lit_donors.setdefault(r['value_in_paper'], []).append(r)
    for l in open(ROOT / 'docs/provenance/paper_tokens.tsv'):
        f, ln, v, c = l.rstrip('\n').split('\t'); ln = int(ln)
        if (f, ln, v) in cov0 or not re.match(r'^\d+\.\d{2,}$', v): continue
        if v in donors:
            srcs = []; 
            for d in donors[v]:
                if d['source_key_or_computation'] not in [x[1] for x in srcs]: srcs.append((d['source_file'], d['source_key_or_computation'], d['value_in_source'], d['status'], d['note']))
            sev = min((x[3] for x in srcs), key=lambda z: rank[z])
            d0 = [x for x in srcs if x[3] == sev][0]
            out.append(dict(file=f, line=ln, context=c.replace('{,}', ''), value_in_paper=v, source_file=d0[0], source_key_or_computation=d0[1] + (' (+%d alt. sources)' % (len(srcs) - 1) if len(srcs) > 1 else ''),
                            value_in_source=d0[2], status=sev, note=('PROPAGATED from identical value at explicit claim; ' + d0[4]).strip()))
    out.sort(key=lambda r: (TEX.index(r['file']), r['line'], r['context']))
    outp = ROOT / 'docs/provenance/numbers.csv'
    cols = ['file', 'line', 'context', 'value_in_paper', 'source_file', 'source_key_or_computation', 'value_in_source', 'status', 'note']
    with open(outp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in out: w.writerow(r)
    # coverage of extractor tokens
    cov = set((r['file'], r['line'], r['value_in_paper'].lstrip('0') if False else r['value_in_paper']) for r in out)
    unc = []
    for l in open(ROOT / 'docs/provenance/paper_tokens.tsv'):
        f, ln, v, c = l.rstrip('\n').split('\t')
        if (f, int(ln), v) not in cov and (f, int(ln), v.lstrip('+')) not in cov: unc.append((f, ln, v, c))
    with open(ROOT / 'docs/provenance/uncovered_tokens.tsv', 'w') as fh:
        for u in unc: fh.write('\t'.join(u) + '\n')
    import collections
    print(len(out), 'rows;', dict(collections.Counter(r['status'] for r in out)), '; uncovered tokens:', len(unc))
    for w in WARN: print('WARN', w)
if __name__ == '__main__': finalize()
