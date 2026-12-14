# UniGeoNet revision — handoff (2026-12-13)

Repo: /media/gmo/linhnx/workspace/workdir_WMD/linh_multitask (HEAD 1dfa80b, nothing committed yet).
Container: `MLR_LinhNX`, repo mounted at /workspace/media/gmo/linhnx/workspace/workdir_WMD/linh_multitask
(run from `source/` with PYTHONPATH=.). GPU: 1x Quadro RTX 5000 16 GB.
Triton containers `jptritonsv-all`, `triton-api-service0` were STOPPED to free the GPU.
Restart them when done: `docker start jptritonsv-all triton-api-service0`.

Master checklist: docs/revision/TODO.md. Target venue: EAAI (Elsevier).

## Done
- P0 provenance audit: docs/provenance/P0_REPORT.md, numbers.csv (1,077 claims; 12 MISMATCH),
  rerun: `python3 docs/provenance/scripts/verify_claims.py`.
- Skills installed: /media/gmo/linhnx/workspace/workdir_WMD/.claude/skills/{sciwrite,humanizer};
  digest: docs/revision/skills_digest.md. Humanizer must NOT add facts (project rule).
- Verified citations + CULane literature table: docs/revision/related_work_sources.md
  (15 new bibitems; corrections: PINet F1 is 74.4 not 72.30; 79.58 is CLRNet-R18, R34 = 79.73;
  drop "SCNN (20M)", "LaneATT-R18 (12M)"; TwinMixing author order Vu before Lam;
  TwinLiteNet+ year 2025; HSCM-Lane vol 21(10) e0359959; RoadGraphFormer drop "Part B" unless confirmed).

## Running (check before doing anything)
1. P2 matched-budget training, runs/rev_8ep/ (LAUNCH_REPORT.md, queue.log, <arm>/train.log).
   Arms: pixelhead_8ep_s42, trilitenet2px_8ep_s42, pixelhead_8ep_s43 (concurrent), pixelhead_8ep_s44 (queued).
   Canonical budget: 8x3500 steps, bs16, AdamW lr 2e-4 wd 5e-4, cosine, warmup 500, EMA 0.999,
   init checkpoints/trilitenet/base_native.pt, task weights det 1.0 / da 0.3 / lane 0.5.
   A relaunch with lane weight 0.5 was requested (first launch used 0.3; partial outputs moved to
   runs/rev_8ep/_aborted_lane03/). VERIFY in LAUNCH_REPORT.md that configs in source/configs/rev/*.yaml
   have lane: 0.5 and that the jobs are running. ETA ~6 h for the 3 concurrent arms, +3-4 h for s44.
   Worktrees: .worktree/<arm>.
2. P1 eval agent (outputs runs/rev_eval/, report runs/rev_eval/P1_REPORT.md). Tasks:
   locked-test protocol (tau frozen from first 2,000 val -> 19,997 test) for all models; topology on
   first 2,000 test frames; fair double-line (UniGeoNet at w=6.0, skeletonized masks, d/cos sensitivity);
   YOLOP-style lane acc; polyline F1 if feasible; UniGeoNet Det AP on full val (det_val_test.json);
   S1 ablation Chamfer on test with tuned tau (s1_test_tuned.json); TriLiteNet-Base night/rainy recheck.
   It modified source/tools/eval_protocol_e0.py, eval_topology_metrics.py, added eval_doubleline_fair.py (uncommitted).

## Next steps (in order)
1. When rev_8ep finishes: run the P1 test protocol + topology + fair double-line on the 8-ep arms.
2. P3: edit source/tools/eval_paired_sig.py -> session-clustered bootstrap (session = 8-hex prefix of
   frame name), per-image Chamfer-F / IoU@2px / IoU@8px / double-line, Holm correction; UniGeoNet
   (3 seeds) vs PixelHead-8ep and TriLiteNet-2px-8ep on locked test. Report deltas in pp with CI.
3. Verifier gate: independent agent re-checks every new number against runs/rev_eval, runs/rev_8ep, and
   decides claims. Decision rule: if PixelHead-8ep ties UniGeoNet on IoU@2px, drop IoU@2px claims and
   centre the paper on width flexibility (IoU@8px from one checkpoint), Chamfer-F and topology.
   Keep negative results.
4. Writing (sciwrite review -> minimal edits -> humanizer review), then verifier scoring:
   - Main tables on LOCKED TEST; val numbers to appendix (+ "unseen" 7,996 subset).
   - Abstract <= ~5 numbers; state single-class vehicle detection.
   - Fix P0 mismatches: Sec.4 l.10 (1,466 are FLAGGED train frames, not excluded sessions; 29 removed =
     4 exact dup + 21 near-dup + 4 eval-overlap; 0 corrupt); S1 Chamfer is val[:1000] not test (or use new
     test numbers); TriLiteNet-Base night/rainy 20.69/19.35 unsourced (file says 21.17/20.23);
     error_profile caption 80-84% not 80-86%; S1 57.03 vs 56.58 = tuned vs tau=0.5 decode;
     TriLiteNet-2px has NO RGB skips and was 3x3000 steps bs8; "3-epoch" controls = 72k samples vs 448k
     canonical (also lr/wd/EMA differ) — say so; Det AP 39.27 is test, UniPercepNet 25.21 is val.
   - Move UniPercepNet-S to appendix; neutral wording for RoadGraphFormer (8 px-supervised, retrained).
   - Related work: add items from related_work_sources.md; honest novelty positioning
     (CenterNet offsets, double-angle/CSL/PSC, Steger NMS, Batra orientation, RCLane/FOLOLane/GANet).
   - CULane: compare with verified literature table incl. params/GFLOPs; state the gap.
   - Neutral subsection titles; fewer numbers per sentence; Discussion explains why.
5. Venue: elsarticle, Highlights, competing interest, funding, data availability, generative-AI statement.
6. Compile: pdflatex x2 in MLR_LinhNX (cd docs), 0 warnings / undefined refs, pdftoppm visual check;
   rerun verify_claims.py against the final text.
7. Sync: git commit (attribution per repo rules) + push to origin (git@github-xlinh2301:xlinh2301/UniGeoNet.git);
   Google Drive — no rclone configured on host; ask the user how to sync (rclone config / gdrive mount).

## Open questions for the user
- Origin of the 19,997 locked-test labels (data/bdd100k/README.md says official bdd100k_labels.zip via a mirror).
- Google Drive sync method/target folder.
- Whether 2 PixelHead seeds are acceptable if s44 is not done tonight.
