"""Export HF parquet (image,label) pairs to the official BDD100K 2021 layout.
usage: export_hf_bitmasks.py <parquet_dir> <bdd100k_root> <task>
Writes <root>/labels/<task>/bitmasks/{train,val}/<name>.png and
       <root>/images/10k_hf/{train,val}/<name>.jpg (only if not already present in images/10k).
Skips files that already exist; prints counts and a sha256 manifest."""
import sys, os, io, glob, hashlib
import pyarrow.parquet as pq

src, root, task = sys.argv[1:4]
os.makedirs(os.path.join(root, "labels"), exist_ok=True)
man = open(os.path.join(root, f"labels/{task}_hf_manifest.sha256"), "a")
for split, pat in [("train", "train-*.parquet"), ("val", "validation-*.parquet")]:
    ldir = os.path.join(root, f"labels/{task}/bitmasks/{split}"); os.makedirs(ldir, exist_ok=True)
    idir = os.path.join(root, f"images/10k_hf/{split}"); os.makedirs(idir, exist_ok=True)
    n = 0
    for f in sorted(glob.glob(os.path.join(src, "data", pat))):
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=200):
            for r in b.to_pylist():
                name = os.path.splitext(r["label"]["path"])[0]
                lp = os.path.join(ldir, name + ".png")
                if not os.path.exists(lp):
                    open(lp, "wb").write(r["label"]["bytes"])
                    man.write(f"{hashlib.sha256(r['label']['bytes']).hexdigest()}  {task}/bitmasks/{split}/{name}.png\n")
                ip = os.path.join(idir, name + ".jpg")
                if not os.path.exists(ip):
                    open(ip, "wb").write(r["image"]["bytes"])
                n += 1
    print(split, n, "pairs", flush=True)
