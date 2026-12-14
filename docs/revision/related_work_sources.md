# Related-work sources for UniGeoNet revision (verified 2026-12-13)

Verification method: CVF Open Access page metadata (citation_* meta tags), arXiv API/abs pages, Crossref API (publisher-deposited metadata, DOI), and the original papers' PDFs from arXiv (tables read with pdftotext). DBLP and OpenReview were behind bot walls and were not used. Nothing below was written from memory. "Verified" means the field was read from the cited URL.

Existing bibliography was read first. Already present (do not re-add): zhou2019centernet, law2018cornernet, qin2020ufld, qin2022ufldv2, liu2021condlanenet, zheng2022clrnet, wang2022ganet, abualsaud2021laneaf, xu2022rclane, ko2021pinet, pan2018scnn, zheng2021resa, tabelini2021laneatt, qu2021fololane, feng2022bezierlanenet, steger1998unbiased, canny1986edge, shit2021cldice, che2025trilitenet, etc.

---

## (A) Ready-to-paste \bibitem block (new items only)

```latex
% --- Orientation / ridge / curvilinear road extraction ---
\bibitem{batra2019orientation}
A.~Batra, S.~Singh, G.~Pang, S.~Basu, C.~V. Jawahar, and M.~Paluri, ``Improved Road Connectivity by Joint Learning of Orientation and Segmentation,'' in \emph{CVPR}, pp.~10385--10393, 2019.

\bibitem{bastani2018roadtracer}
F.~Bastani, S.~He, S.~Abbar, M.~Alizadeh, H.~Balakrishnan, S.~Chawla, S.~Madden, and D.~DeWitt, ``RoadTracer: Automatic Extraction of Road Networks From Aerial Images,'' in \emph{CVPR}, pp.~4720--4728, 2018.

\bibitem{he2020sat2graph}
S.~He, F.~Bastani, S.~Jagwani, M.~Alizadeh, H.~Balakrishnan, S.~Chawla, M.~M. Elshrif, S.~Madden, and M.~A. Sadeghi, ``Sat2Graph: Road Graph Extraction Through Graph-Tensor Encoding,'' in \emph{ECCV}, pp.~51--67, 2020.

% --- Heatmap / sub-pixel coordinate regression ---
\bibitem{nibali2018dsnt}
A.~Nibali, Z.~He, S.~Morgan, and L.~Prendergast, ``Numerical Coordinate Regression with Convolutional Neural Networks,'' \emph{arXiv preprint arXiv:1801.07372}, 2018.

% --- Periodic / double-angle style orientation encodings ---
\bibitem{yang2020csl}
X.~Yang and J.~Yan, ``Arbitrary-Oriented Object Detection with Circular Smooth Label,'' in \emph{ECCV}, pp.~677--694, 2020.

\bibitem{yu2023psc}
Y.~Yu and F.~Da, ``Phase-Shifting Coder: Predicting Accurate Orientation in Oriented Object Detection,'' in \emph{CVPR}, pp.~13354--13363, 2023.

\bibitem{zhou2019continuity}
Y.~Zhou, C.~Barnes, J.~Lu, J.~Yang, and H.~Li, ``On the Continuity of Rotation Representations in Neural Networks,'' in \emph{CVPR}, pp.~5745--5753, 2019.

% --- Vectorized maps / lane topology ---
\bibitem{li2022hdmapnet}
Q.~Li, Y.~Wang, Y.~Wang, and H.~Zhao, ``HDMapNet: An Online HD Map Construction and Evaluation Framework,'' in \emph{ICRA}, pp.~4628--4634, 2022.

\bibitem{liao2023maptr}
B.~Liao, S.~Chen, X.~Wang, T.~Cheng, Q.~Zhang, W.~Liu, and C.~Huang, ``MapTR: Structured Modeling and Learning for Online Vectorized HD Map Construction,'' in \emph{ICLR}, 2023.

\bibitem{li2023toponet}
T.~Li, L.~Chen, H.~Wang, Y.~Li, J.~Yang, X.~Geng, S.~Jiang, Y.~Wang, H.~Xu, C.~Xu, J.~Yan, P.~Luo, and H.~Li, ``Graph-Based Topology Reasoning for Driving Scenes,'' \emph{arXiv preprint arXiv:2304.05277}, 2023.

\bibitem{wang2023openlanev2}
H.~Wang, T.~Li, Y.~Li, L.~Chen, C.~Sima, Z.~Liu, B.~Wang, P.~Jia, Y.~Wang, S.~Jiang, F.~Wen, H.~Xu, P.~Luo, J.~Yan, W.~Zhang, and H.~Li, ``OpenLane-V2: A Topology Reasoning Benchmark for Unified 3D HD Mapping,'' in \emph{NeurIPS Datasets and Benchmarks Track}, vol.~36, pp.~18873--18884, 2023.

% --- Recent 2D lane detectors ---
\bibitem{honda2024clrernet}
H.~Honda and Y.~Uchida, ``CLRerNet: Improving Confidence of Lane Detection With LaneIoU,'' in \emph{WACV}, pp.~1176--1185, 2024.

\bibitem{qi2024clrkdnet}
W.~Qi, G.~Zhao, F.~Ma, L.~Zheng, J.~Ma, and M.~Liu, ``CLRKDNet: Speeding Up Lane Detection With Knowledge Distillation,'' in \emph{IEEE ITSC}, pp.~679--686, 2024.

\bibitem{wang2025polarrcnn}
S.~Wang, J.~Liu, X.~Cao, Z.~Song, and K.~Sun, ``Polar R-CNN: End-to-End Lane Detection With Fewer Anchors,'' \emph{IEEE Trans. Intell. Transp. Syst.}, vol.~26, no.~9, pp.~13967--13979, 2025.

% --- Multi-task driving perception ---
\bibitem{wang2024ayolom}
J.~Wang, Q.~M.~J. Wu, and N.~Zhang, ``You Only Look at Once for Real-Time and Generic Multi-Task,'' \emph{IEEE Trans. Veh. Technol.}, vol.~73, no.~9, pp.~12625--12637, 2024.
```

Source URLs and verification detail per key:

| key | verified from | note |
|---|---|---|
| batra2019orientation | https://openaccess.thecvf.com/content_CVPR_2019/html/Batra_Improved_Road_Connectivity_by_Joint_Learning_of_Orientation_and_Segmentation_CVPR_2019_paper.html | authors, pp. 10385-10393 read from CVF meta tags |
| bastani2018roadtracer | https://openaccess.thecvf.com/content_cvpr_2018/html/Bastani_RoadTracer_Automatic_Extraction_of_Road_Networks_From_Aerial_Images_CVPR_2018_paper.html ; https://arxiv.org/abs/1802.03680 | pp. 4720-4728 |
| he2020sat2graph | https://arxiv.org/abs/2007.09547 ; https://doi.org/10.1007/978-3-030-58586-0_4 | ECCV 2020 (LNCS), pp. 51-67 per Crossref. Crossref lists 9 authors; arXiv lists "Amin Sadeghi", so the last-author initials "M. A. Sadeghi" in the bibitem are a guess: **check the Springer author list before pasting** (use "A.~Sadeghi" if unsure, matching arXiv). |
| nibali2018dsnt | https://arxiv.org/abs/1801.07372 | arXiv only; no journal-ref on page |
| yang2020csl | https://arxiv.org/abs/2003.05597 ; https://doi.org/10.1007/978-3-030-58598-3_40 | ECCV 2020 pp. 677-694 (Crossref); authors Xue Yang, Junchi Yan |
| yu2023psc | https://openaccess.thecvf.com/content/CVPR2023/html/Yu_Phase-Shifting_Coder_Predicting_Accurate_Orientation_in_Oriented_Object_Detection_CVPR_2023_paper.html ; https://doi.org/10.1109/CVPR52729.2023.01283 | pp. 13354-13363 |
| zhou2019continuity | https://openaccess.thecvf.com/content_CVPR_2019/html/Zhou_On_the_Continuity_of_Rotation_Representations_in_Neural_Networks_CVPR_2019_paper.html ; https://arxiv.org/abs/1812.07035 | pp. 5745-5753 |
| li2022hdmapnet | https://doi.org/10.1109/ICRA46639.2022.9812383 (Crossref); https://arxiv.org/abs/2107.06307 | ICRA 2022, pp. 4628-4634 |
| liao2023maptr | https://arxiv.org/abs/2208.14437 | "Accepted to ICLR 2023 as Spotlight" from arXiv comments. Page numbers not applicable (OpenReview); OpenReview page was bot-blocked, so venue rests on the arXiv comment. |
| li2023toponet | https://arxiv.org/abs/2304.05277 | arXiv-only; the model is called TopoNet in the paper body, title is "Graph-based Topology Reasoning for Driving Scenes". No journal/conference record found. |
| wang2023openlanev2 | https://arxiv.org/abs/2304.10440 ; https://doi.org/10.52202/075280-0827 (Crossref: NeurIPS 36, pp. 18873-18884) | arXiv comment: "Accepted by NeurIPS 2023 Track on Datasets and Benchmarks". Author list in the bibitem beyond the first three (Wang, Li, Li, Chen seen) was NOT fully read from the page (arXiv API showed first 3 only): **complete the author list from https://arxiv.org/abs/2304.10440 before pasting**, or write "H. Wang et al." |
| honda2024clrernet | https://openaccess.thecvf.com/content/WACV2024/html/Honda_CLRerNet_Improving_Confidence_of_Lane_Detection_With_LaneIoU_WACV_2024_paper.html ; https://arxiv.org/abs/2305.08366 | CVF pagination 1176-1185; IEEE Xplore/Crossref (10.1109/WACV57701.2024.00121) gives 1165-1174. Pick one consistently. The existing bibliography uses IEEE pagination for CLRNet and BezierLaneNet (888-897, 17041-17049), so for consistency use 1165--1174. |
| qi2024clrkdnet | https://doi.org/10.1109/ITSC58415.2024.10920200 (Crossref: ITSC 2024, pp. 679-686, 6 authors); https://arxiv.org/abs/2405.12503 (5 authors, no J. Ma) | use the IEEE 6-author list |
| wang2025polarrcnn | https://doi.org/10.1109/TITS.2025.3564979 (Crossref: vol 26, issue 9, pp. 13967-13979, Sept 2025); https://arxiv.org/abs/2411.01499 | arXiv authors Shengqi Wang, Junmin Liu, Xiangyong Cao, Zengjie Song, Kai Sun |
| wang2024ayolom | https://doi.org/10.1109/TVT.2024.3394350 (Crossref: vol 73, no 9, pp 12625-12637, 2024); https://arxiv.org/abs/2310.01641 | author names: Jiayuan Wang, Q. M. Jonathan Wu, Ning Zhang |

---

## (B) Positioning notes (what each does, and how it differs from UniGeoNet)

Batra 2019 (orientation learning for road extraction). Adds a per-pixel road-orientation task alongside the segmentation mask on SpaceNet and DeepGlobe, to enforce connectivity. Abstract-verified: it is a connectivity-supervision auxiliary task plus a refinement stage. It does not decode a centerline by normal-direction NMS or render at arbitrary width; the orientation is an auxiliary, not a decoding primitive. Honest statement: "predicting orientation jointly with a road mask has precedent in aerial road extraction [Batra]"; UniGeoNet differs by using the tangent field to drive ridge suppression and width-free rendering on a vehicle-view 3-task network. I did not verify whether Batra uses a 180-degree (undirected) angle encoding (not stated in the abstract), so do not claim it uses or lacks double-angle encoding.

RoadTracer 2018. Iterative CNN-guided graph tracing from aerial images; replaces segmentation plus heuristic post-processing. Relevant only as "topology-aware road extraction avoids binary-mask post-processing"; not a dense-field method. Cite lightly, or drop.

Sat2Graph 2020. Graph-tensor encoding: a dense tensor representing road graph vertices and edge directions, decoded to a graph. Closest in spirit to a dense encoding that is decoded into vector geometry; differs in domain (aerial) and in target (graph with junction topology) versus UniGeoNet's per-lane centerline with local normal-NMS and stroke-width-free rendering. (Description from the arXiv title/abstract page; I did not read the full text.)

DSNT 2018. Differentiable spatial-to-numerical transform for coordinate regression from heatmaps; the lineage for "sub-pixel localization from heatmaps". UniGeoNet's offset map O is the CenterNet-style alternative (offset regression, not a soft-argmax). Cite alongside CenterNet to acknowledge both sub-pixel strategies. Abstract page fetched only had author/date; role description is my own summary of the well-known method, so keep the claim to "heatmap-based numerical coordinate regression".

CSL 2020. Shows regression-based rotated-box detectors suffer boundary discontinuity from angular periodicity (abstract-verified) and addresses it by classifying angles with a circularly smoothed label. Precedent that periodicity is an issue; a classification fix, not a continuous (cos 2theta, sin 2theta) encoding.

PSC 2023. Maps rotational periodicity into the phase of sinusoids (dual-frequency version), solving boundary discontinuity and square-like problems (abstract-verified). The closest published analogue to a phase/trig encoding of angle: UniGeoNet's double-angle tangent (cos 2theta, sin 2theta) is a single-frequency special case for 180-degree symmetry. Position honestly: the encoding is not new; the use for lane centerline tangents with NMS is the application.

Zhou 2019 continuity. Defines continuous representations and shows 2D rotations are continuously representable as (cos, sin) while 3D rotations need 5D/6D (abstract-verified: "continuous representations for 2D, 3D, and n-dimensional rotations"). Justifies why a 2-vector, not a raw angle, is the right regression target. It concerns rotations, not 180-degree axial symmetry; do not say it addresses undirected lines.

HDMapNet 2022. Produces an online vector HD map in BEV from camera/LiDAR via semantic segmentation, instance embedding, and direction prediction, then vectorizes. (Description from title/venue; the method summary (segmentation + embedding + direction) is from my reading of the paper's well-known design and was not re-read from the PDF.) It uses a direction field for vectorization, which is a precedent for the tangent branch; it works in BEV with multi-sensor inputs, versus UniGeoNet's front-view image.

MapTR 2023. Models map elements as permutation-equivalent point sets with a transformer decoder (hierarchical query, permutation-equivalent modeling), end-to-end vector output. Contrasts with UniGeoNet's dense field plus classical decoding. Position: UniGeoNet is a dense-field alternative to set-prediction vectorization; not a BEV method.

TopoNet 2023 and OpenLane-V2 2023. Lane-centerline detection with topology (lane-lane connectivity, lane-traffic element) in the OpenLane-V2 benchmark. UniGeoNet predicts no topology graph; cite as the direction where lane output feeds topology reasoning and note UniGeoNet's lane centerline output could feed such a stage (hypothesis, unrun).

CLRerNet 2024. Introduces LaneIoU (accounting for local lane angle) for label assignment and loss in CLRNet; reports 81.12 +/- 0.04 CULane F1 (DLA34, single-model mean) and 81.43 with its best configuration. Anchor-based; different output parameterization from a dense field.

CLRKDNet 2024. Distills CLRNet into a smaller student (reported inference-time reduction of up to 60%). Efficiency-focused; still an anchor/prior detector. Reported CULane F1 81 area (DLA34 80.68 / 80.71 with data removal; R18-type 79.66 vs CLRNet 79.58 per its Table). Parameter counts not found in the text I read.

Polar R-CNN 2025. Anchor-based two-stage detector with local/global polar-coordinate anchors, 20 anchors instead of 192, NMS-free option; CULane F1 80.81 (R18), 81.49 (DLA34) per its Table I. Recent strongest-in-class example; not lightweight in the multi-task sense.

A-YOLOM 2024. Real-time BDD100K multi-task (detection, drivable area, lane segmentation) YOLO-style network with an adaptive concatenation neck and all-conv segmentation heads; arXiv text: mAP50 81.1, drivable mIoU 91.0, lane IoU 28.8, parameter count 4.43M (A-YOLOM(n)) and 13.61M (s), versus YOLOP 7.9M (Table I of the arXiv version). Same task trio as UniGeoNet, but masks at fixed stroke width; it is the lightest published BDD100K three-task baseline I found with an exact count, though TriLiteNet and TwinLiteNet+ (already cited) are comparable. Note that these arXiv numbers (v4) may differ from the T-VT final version; check before putting them in a table.

---

## (C) CULane test F1 (IoU 0.5), values read from original papers (or cited as such)

Column "Source" = paper table where the value was read. "GFLOPs/MACs" are only listed where an original paper reports them; third-party numbers are marked.

| Method | Backbone | F1@0.5 | Params / compute where reported | Source (URL) |
|---|---|---|---|---|
| SCNN | VGG16 | 71.60 | none in SCNN paper; 218.6 GFLOPs (CLRerNet Table 2) / 328.4 GFLOPs (CondLaneNet Table 4), third-party, they disagree | https://arxiv.org/abs/1712.06080 (Table total 71.6) |
| UFLD | ResNet-18 | 68.4 | 8.4 GFLOPs (CLRNet table, third-party); 322.5 FPS original | https://arxiv.org/abs/2004.11757 (Table 6) |
| UFLD | ResNet-34 | 72.3 | 16.9 GFLOPs (CLRNet table, third-party) | same |
| UFLDv2 | ResNet-18 | 74.7 (75.0 with the `*` setting) | GFLOPs not found in TPAMI text | https://arxiv.org/abs/2206.07389 (Table 7) |
| UFLDv2 | ResNet-34 | 75.9 (76.0 `*`) | - | same |
| LaneATT | ResNet-18 | 75.09 in LaneATT's own paper; 75.13 in CondLaneNet, CLRNet, CLRerNet and GANet tables | 9.3 GMACs (LaneATT Table); params for R18 not reported (R34 = 22.13M in ablation) | https://arxiv.org/abs/2010.12035 |
| LaneATT | ResNet-34 | 76.68 | 18.0 GMACs; 22.13M params | same |
| CondLaneNet | ResNet-18 ("Small") | 78.14 | 10.2 GFLOPs | https://arxiv.org/abs/2105.05003 (Table 4) |
| CondLaneNet | ResNet-34 | 78.74 | 19.6 GFLOPs | same |
| CLRNet | ResNet-18 | 79.58 | 11.9 GFLOPs (CLRNet Table 1) | https://arxiv.org/abs/2203.10350 |
| CLRNet | ResNet-34 | **79.73** | 21.5 GFLOPs | same |
| CLRNet | DLA34 | 80.47 | 18.5 GFLOPs (CLRNet); 18.4 (CLRerNet) | same; https://arxiv.org/abs/2305.08366 |
| CLRerNet | DLA34 | 81.12 +/- 0.04 (single-model mean); 81.43 +/- 0.14 for the best variant (marked with extra symbol in Table 2) | 18.4 GFLOPs | https://arxiv.org/abs/2305.08366 (Table 2) |
| PINet | stacked hourglass, 4H | **74.4** (1H 69.4, 2H 73.8, 3H 74.3) | 4.06M params (4H), 1.08M (1H); 25 FPS (4H) | https://arxiv.org/abs/2002.06604 (Tables on CULane and parameters) |
| RESA | ResNet-34 | 74.5 | GFLOPs/params not found | https://arxiv.org/abs/2008.13719 (ResNet-50: 75.3) |
| LaneAF | DLA-34 | 77.41 | 22.2 GMACs from LaneAF TuSimple table "MACs (G)"; 23.6 GFLOPs in CLRNet table | https://arxiv.org/abs/2103.12040 (F1 in text and CLRNet Table 1) |
| GANet-S | not stated in paper text I read | 78.79 (M 79.39, L 79.63) | no params/GFLOPs found; 153 FPS | https://arxiv.org/abs/2204.07335 (Table 2) |
| Polar R-CNN | ResNet-18 / ResNet-34 / DLA34 | 80.81 / 80.92 / 81.49 | not extracted | https://arxiv.org/abs/2411.01499 (Table I) |
| CLRKDNet | DLA34 | 80.68 (80.71 with data removal) | not found | https://arxiv.org/abs/2405.12503 |

Check against the paper's appendix (reviewer-checkable statements):

| Appendix claim | Result |
|---|---|
| SCNN (20M) 71.60 | F1 71.60 verified. The "20M" parameter count is NOT in the SCNN paper and was not verified; cite the source or drop it. |
| PINet 72.30 | **Not supported.** PINet's CULane total is 74.4 (4H), 74.3 (3H), 73.8 (2H), 69.4 (1H). 72.3 is the "Crowded" category value for PINet(4H). Correct the table. |
| LaneATT-R18 (12M) 75.13 | 75.13 matches the number printed in CondLaneNet/CLRNet/CLRerNet/GANet tables; LaneATT's own paper prints 75.09. The "12M" is NOT verified (LaneATT reports only R34 at 22.13M). Use 75.13 with a note, or 75.09 with the original paper. |
| CondLane-R18 78.14 | Verified (10.2 GFLOPs). |
| CLRNet-R34 79.58 | **Wrong label.** 79.58 is CLRNet-**R18**; CLRNet-R34 is 79.73. |

---

## (D) Item 8: status of existing references

| Key | Finding | Source |
|---|---|---|
| ton2027roadgraphformer | Exists. Crossref: Applied Soft Computing, vol. 204, article number 116499, authors Q. T. Ton, T. H. Vu, T. N. Vu, T. Le, DOI 10.1016/j.asoc.2026.116499, record created 2026-09-22, issue date January 2027. So the year 2027 matches the journal's issue date (print volume dated Jan 2027), and vol. 204 is correct. "Part B" is NOT in Crossref's record; I could not retrieve the ScienceDirect page (redirect via https://linkinghub.elsevier.com/retrieve/pii/S1568494626019472 returned no metadata), so "Part B", and whether the article is already in an issue or "in press", is unconfirmed. Safe form: add DOI and write "vol. 204, Art. no. 116499, 2027" (drop "Part B" unless confirmed), or mark it as "online 2026, issue Jan. 2027". | https://api.crossref.org/works/10.1016/j.asoc.2026.116499 |
| ton2026unipercepnet | Confirmed: Data Technologies and Applications 60(2), pp. 367-391; online 2026-03-02, issue date 2026-04-09; DOI 10.1108/DTA-08-2025-0745; authors order Ton, Luu, Vu (T.-H.), Le, Vu (T.-N.) matches. Note: the bibitem currently lists "T.~Le, and T.-N. Vu", consistent. | https://api.crossref.org/works/10.1108/dta-08-2025-0745 |
| ton2026hscmlane | Confirmed published: PLOS ONE vol. 21, no. 10, e0359959, 7 Oct 2026, DOI 10.1371/journal.pone.0359959. Add vol/no/article number. | https://api.crossref.org/works/10.1371/journal.pone.0359959 |
| do2026twinmixing | Confirmed: Results in Engineering vol. 30, 109982, June 2026, DOI 10.1016/j.rineng.2026.109982. **Author order correction:** Crossref lists Do, Che, Phan, **Vu (Duc-Lung), Lam (Duc-Khai)**; the paper currently has "D.-K. Lam, and D.-L. Vu" (Lam before Vu). Fix to "M.-K. Do, Q.-H. Che, D.-D. Phan, D.-L. Vu, and D.-K. Lam". | https://api.crossref.org/works/10.1016/j.rineng.2026.109982 |
| che2024twinlitenetplus | Confirmed: Computers and Electrical Engineering vol. 128, 110694, dated Dec 2025, DOI 10.1016/j.compeleceng.2025.110694; authors Che, Le, Pham, Nguyen, Lam match. Key says 2024 but year is 2025 (key only; harmless, or rename to che2025twinlitenetplus). Crossref title shows a stray "TwinLiteNet" token before the plus markup; text is "TwinLiteNet+: A Stronger Model for Real-Time Drivable Area and Lane Segmentation" (as in existing bibitem, not re-read from publisher page). | https://api.crossref.org/works/10.1016/j.compeleceng.2025.110694 |

Other existing references re-checked against CVF/Crossref: GANet pp. 1392-1401 (CVF) OK; FOLOLane pp. 14122-14130 OK; CondLaneNet ICCV pp. 3773-3782 OK; LaneATT pp. 294-302 OK; clDice pp. 16560-16569 OK; UFLDv2 TPAMI 46(5) 2555-2568 OK (Crossref); PINet TITS 23(7) 8949-8958 OK (Crossref). CLRNet and BezierLaneNet: CVF pages are 898-907 and 17062-17070 whereas the paper uses IEEE Xplore pages 888-897 and 17041-17049 (both from Crossref; both defensible, they differ by publisher); keep consistent with whichever source you choose. HybridNets/YOLOPv2 arXiv ids not re-checked.

---

## (E) Not verified / caveats

- DBLP and OpenReview blocked automated access; MapTR's ICLR 2023 status relies on the arXiv comment. TopoNet has no conference record found (cited as arXiv).
- ScienceDirect and Springer author pages were not readable: Sat2Graph last-author initials and the OpenLane-V2 full author list need a final check against the publisher/arXiv page (see table notes).
- RoadGraphFormer "Part B" and in-press status unconfirmed.
- Params/GFLOPs not reported in original papers for: SCNN, UFLDv2 (GFLOPs), RESA, GANet-S, CLRNet (params), CondLaneNet (params), LaneATT-R18 (params), PINet GFLOPs. The paper's "SCNN (20M)", "LaneATT-R18 (12M)" counts are not supported by sources I read. Third-party GFLOPs values quoted above come from CLRNet/CLRerNet/CondLaneNet tables, not the original papers.
- GANet-S backbone not stated in the text I extracted.
- Batra et al.: whether orientation is represented with a 180-degree (axial) encoding was not verified.
- Descriptions of HDMapNet's method internals, MapTR's decoder, TopoNet, and Sat2Graph in (B) are summaries not re-read from the full PDFs (only titles/venues/abstract metadata were fetched for these). A-YOLOM numbers come from the arXiv version; confirm against the T-VT version.
- CLRKDNet and Polar R-CNN numbers were read from the arXiv versions of those papers.
