# UniGeoNet revision TODO (started 2026-12-13)

Target venue: EAAI (Elsevier, elsarticle). Status legend: [ ] todo, [~] running, [x] done.
Triton containers `jptritonsv-all` and `triton-api-service0` were stopped to free the GPU
(restart: `docker start jptritonsv-all triton-api-service0`).

## P0 Provenance audit (CPU)
- [x] P0.1 numbers.csv (1,077 claims: 12 MISMATCH; docs/provenance/P0_REPORT.md): every number in docs/*.tex mapped to runs/ source
- [x] P0.2 resolve known conflicts (S1 57.03/56.58; 1,466 sessions/frames; 29 vs 0 corrupt; TriLiteNet-2px config; locked-test label source)

## P1 Evaluation protocol (eval only)
- [x] P1.1 add --split/--tau-from to eval_protocol_e0.py, eval_topology_metrics.py
- [x] P1.2 locked-test (tau frozen from 2,000 val) for all existing checkpoints
- [x] P1.3 fair double-line: UniGeoNet w=6.0; skeletonized masks; metric sensitivity sweep
- [x] P1.4 standard metrics: lane accbal (BDD100K locked test), polyline instance F1 (CULane/CurveLanes)

## P2 Matched-budget baselines (GPU, 8 x 3,500, bs16, lr 2e-4)
- [x] PixelHead-8ep seed 42
- [x] TriLiteNet-2px-8ep seed 42
- [x] PixelHead-8ep seed 43
- [x] PixelHead-8ep seed 44
- [ ] (optional) LaneAF-MTL-8ep (skipped per scope; TriLiteNet-2px-8ep + 3-seed PixelHead-8ep completed)

## P3 Statistics
- [x] session-clustered bootstrap, per-image Chamfer-F/IoU/double-line, Holm; vs PixelHead-8ep, TriLiteNet-2px-8ep

## Verifier gate (before writing)
- [x] independent verifier reviews all new numbers + claims decision

## P4 Writing (sciwrite + humanizer skills)
- [x] install skills (labarba/sciwrite @5b2ef3b, blader/humanizer @a7d8ee0) — digest: docs/revision/skills_digest.md
- [x] abstract / intro / related work / Sec.4 on locked test / discussion / UniPercepNet to appendix
- [x] verifier scoring of the rewrite (Numbers + SciWrite/Humanizer auditors)

## P5 Venue compliance
- [x] elsarticle, highlights, declarations, data availability, AI-use statement

## P6 Compile + verify
- [x] pdflatex x2 in MLR_LinhNX, 0 warnings/undefined refs, visual check
- [x] final provenance re-run (1,371 rows; 0 MISMATCH / 0 NOT_FOUND / 0 WARN)

## Sync
- [x] git commit + push
- [x] Google Drive sync
