"""Convert BDD100K 2018 lane polylines to Scalabel lane_mark format for
`python -m bdd100k.label.to_mask -m lane_mark`.
Input: a directory of per-image JSONs (mirror's bdd100k_labels.zip: 100k/<split>/<id>.json with
  frames[0].objects[*] = {category: "lane/<type>", attributes: {direction, style},
  poly2d: [[x, y, "L"|"C"], ...]}), or a single combined JSON list in the old
  bdd100k_labels_images_<split>.json format (category "lane", attributes laneType/laneDirection/laneStyle,
  poly2d: [{vertices, types, closed}]).
usage: bdd_lane2018_to_scalabel.py <in_dir_or_json> <out.json>"""
import json, os, sys

VALID = {"crosswalk", "double other", "double white", "double yellow",
         "road curb", "single other", "single white", "single yellow"}
src, dst = sys.argv[1], sys.argv[2]

def lanes_per_image(d, name):
    objs = []
    for fr in d.get("frames") or []:
        objs += fr.get("objects") or []
    out = []
    for o in objs:
        cat = str(o.get("category", ""))
        if not cat.startswith("lane/") or not o.get("poly2d"):
            continue
        cat = cat[5:]
        if cat not in VALID:
            continue
        pts = o["poly2d"]
        a = o.get("attributes") or {}
        out.append({"id": str(o.get("id")), "category": cat,
                    "poly2d": [{"vertices": [[p[0], p[1]] for p in pts],
                                "types": "".join(str(p[2]) if len(p) > 2 else "L" for p in pts),
                                "closed": False}],
                    "attributes": {"laneDirection": a.get("direction", "parallel"),
                                   "laneStyle": a.get("style", "solid")}})
    return {"name": name + ".jpg", "labels": out}

def lanes_combined(f):
    out = []
    for lb in f.get("labels") or []:
        a = lb.get("attributes") or {}
        if lb.get("category") != "lane" or a.get("laneType") not in VALID or not lb.get("poly2d"):
            continue
        out.append({"id": str(lb.get("id")), "category": a["laneType"],
                    "poly2d": [{"vertices": p["vertices"], "types": p.get("types", "L" * len(p["vertices"])),
                                "closed": bool(p.get("closed", False))} for p in lb["poly2d"]],
                    "attributes": {"laneDirection": a.get("laneDirection", "parallel"),
                                   "laneStyle": a.get("laneStyle", "solid")}})
    return {"name": f["name"], "labels": out}

frames = []
if os.path.isdir(src):
    for fn in sorted(os.listdir(src)):
        if fn.endswith(".json"):
            frames.append(lanes_per_image(json.load(open(os.path.join(src, fn))), fn[:-5]))
else:
    frames = [lanes_combined(f) for f in json.load(open(src))]
json.dump(frames, open(dst, "w"))
print(f"{src}: {len(frames)} frames, {sum(len(f['labels']) for f in frames)} lane labels")
