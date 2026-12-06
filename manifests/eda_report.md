# Pre-Training Data Manifest, Split Lock & EDA Report

Generated: `2026-11-29T17:01:32.317184+00:00`

## 1. Dataset Readiness Inventory
| Dataset | Tasks | Status | Train | Val/Test | Labels |
|---|---|---|---:|---:|---|
| bdd100k_10k_ins_seg | det,ins_seg | READY | 7000 | 1000 | YES (bitmasks train=7000, val=1000) |
| coco_val2017 | det,ins_seg | READY_EVAL_ONLY | 0 | 5000 | YES (instances_val2017.json) |
| tusimple | lane | PARTIAL_500_OF_6408_TORRENT_ACTIVE | 200 | 300 | PARTIAL (500/6408 paired; 5908 missing while TuSimple.zip torrent downloads) |
| coco_train2017 | det,ins_seg | DOWNLOADING | 0 | 0 | JSON ready; train2017 images pending |
| bdd100k_100k | det,lane,drivable | READY_LOCKED | 69978 | 9996 (val) + 19997 (test) | YES (packed drivable 0/1/2 + lane 2px PNG + 100K JSON) |
| culane | lane | DOWNLOADING | 0 | 0 | NO (list only; image tars downloading) |
| curvelanes | lane | DOWNLOADING | 0 | 0 | NO (downloading) |

## 2. BDD100K 10K Instance Segmentation EDA & Anti-Leakage Lock
- Total pairs scanned: **8000** (missing pairs: 0, corrupt: 0)
- Resolutions: `{'1280x720': 8000}`
- Empty instance images (0 valid boxes): **128**
- Instances per image: `{'total': 102161, 'min': 0, 'median': 12.0, 'mean': 12.77, 'p95': 27, 'max': 66}`
- Exact SHA256 duplicates removed: **1** -> `[['4bad37dd-d3870001', '4bad37dd-ae730001']]`
- Near-duplicates removed (dHash <= 2): **70**
- Clip-ID overlap between source=train and held-out test removed from train: **36** images
- Locked active split counts: `{'excluded': 107, 'test': 986, 'train': 6236, 'val': 671}`
- Box scale @ raw 1280x720: `{'small': 45471, 'medium': 38148, 'large': 18542}`
- Box scale @ resized 480x800: `{'small': 64932, 'medium': 27182, 'large': 10047}`

### BDD100K 10K Class Distribution & Geometry Verification
| cat_id | label_idx | name | instances | % | small% | medium% | large% | median_area | median_h/w |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | pedestrian | 11109 | 10.87 | 52.8 | 41.2 | 6.0 | 935.0 | 2.517 |
| 2 | 1 | rider | 513 | 0.5 | 41.3 | 44.1 | 14.6 | 1540.0 | 1.952 |
| 3 | 2 | car | 82882 | 81.13 | 44.8 | 36.5 | 18.8 | 1312.0 | 0.788 |
| 4 | 3 | truck | 4373 | 4.28 | 26.6 | 41.3 | 32.1 | 3392.0 | 0.872 |
| 5 | 4 | bus | 1852 | 1.81 | 29.9 | 37.5 | 32.6 | 3408.0 | 0.863 |
| 6 | 5 | train | 72 | 0.07 | 8.3 | 48.6 | 43.1 | 6412.0 | 0.694 |
| 7 | 6 | motorcycle | 443 | 0.43 | 37.2 | 43.3 | 19.4 | 1802.0 | 1.222 |
| 8 | 7 | bicycle | 917 | 0.9 | 43.6 | 44.4 | 12.0 | 1269.0 | 1.348 |

## 3. COCO val2017 EDA & Lock
- Total images in JSON: **5000**, scanned: **5000** (missing: 0, corrupt: 0)
- Exact SHA256 duplicates: **0** -> `[]`
- Empty images: **48**
- Instances summary: `{'total': 36334, 'median': 4.0, 'mean': 7.27, 'max': 62}`
- Box scale (raw): `{'medium': 12775, 'large': 12106, 'small': 11453}`
- Top 5 classes: `[['person', 10777], ['car', 1918], ['chair', 1771], ['book', 1129], ['bottle', 1013]]`

## 4. TuSimple Lane Segmentation EDA & Lock
- Total scanned: **500** (missing: 5908, corrupt: 0)
- Resolutions: `{'1280x720': 500}`
- Sub-batches: `{'test:0530': 100, 'test:0531': 66, 'test:0601': 67, 'train_val:0313-1': 100, 'train_val:0313-2': 100, 'train_val:0601': 33, 'train_val:0531': 34}`
- Empty mask images: **0** | Mean foreground lane pixels: **4.388%** | Lanes/img: `{'min': 2, 'median': 4.0, 'max': 5}`
- Exact SHA256 duplicates: **1**, Near-dups (`dHash <= 2`): **56**, Clip overlap: **0**
- Locked active split counts: `{'excluded': 57, 'test': 232, 'train': 190, 'val': 21}`

## 5. BDD100K 100K Driving (Det + Drivable + Lane 2px)

- **Paired scanned**: `100000` (missing `0`, corrupt `0`, Bezier fallbacks area=`0` lane=`0`)
- **Locked splits**: `train=69978` / `val=9996` / `test=19997` / `excluded=29` (`exact_dup=4`, `near_dup_dhash<=2=21`, `clip_leak=4`)
- **Cross-dataset 10K guard**: `1466` `100k/train` samples share `clip_id` with `10k val|test` and are flagged (`overlaps_10k_eval=1`) so 4-task `UniPercepNet-L` skips them.
- **Mask density**: mean drivable `16.924%` (`empty=4333`), mean lane-2px `0.76%` (`empty=4777`)
- **Timeofday**: `{'daytime': 52504, 'night': 39993, 'dawn/dusk': 7287, 'undefined': 216}`
- **Weather**: `{'overcast': 12591, 'clear': 53514, 'undefined': 11631, 'rainy': 7127, 'snowy': 7891, 'partly cloudy': 7065, 'foggy': 181}`
- **Det classes (all 100K JSONs)**: `{'car': 1021463, 'traffic sign': 343773, 'traffic light': 265902, 'person': 129296, 'truck': 42946, 'bus': 16497, 'bike': 10228, 'rider': 6462, 'motor': 4295, 'train': 179}`
- **Det scale buckets (raw 1280x720)**: `{'medium': 592885, 'small': 1015609, 'large': 232547}`

## 6. MS COCO 2017 (Train2017 + Val2017)

- **Total scanned**: `123287` (missing `0`, corrupt `0`)
- **Locked splits**: `train=113503` / `val=4729` / `test=5000` / `excluded=55` (`exact_dup=14`, `near_dup_dhash<=2=41`)
- **Train2017 Top 5 classes**: `[('person', 257249), ('car', 43532), ('chair', 38071), ('book', 24075), ('bottle', 24070)]`
- **Train2017 Box Scale**: `{'medium': 299077, 'large': 283502, 'small': 267323}`
