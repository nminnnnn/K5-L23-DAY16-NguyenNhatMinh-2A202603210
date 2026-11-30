"""Run from the repository root. Images and model weights are cached locally."""
import csv
import hashlib
import json
import random
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep


CACHE = Path(".cache")
OUT = Path("evidence")
BASE = "https://s3.amazonaws.com/images.cocodataset.org/"
K = 20
MANIFEST_COLUMNS = (
    "sample_id,source_name,source_url,source_version,source_item_id,access_date,"
    "license_ref,rights_status,approved_use,rights_checked_on,rights_checked_by,"
    "share_allowed,transformations,checksum,role,group_id"
).split(",")


def download(pair):
    url, path = pair
    if path.exists():
        return
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as response, path.with_suffix(".part").open("wb") as fp:
                shutil.copyfileobj(response, fp)
            path.with_suffix(".part").replace(path)
            return
        except OSError:
            if attempt == 3:
                raise
            sleep(2 ** attempt)


def dump(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf8")


def verify_people(predictions, ground_truth):
    available = set(range(len(ground_truth)))
    for box, confidence in sorted(predictions, key=lambda item: -item[1]):
        if confidence < .30 or not available:
            break
        index = max(sorted(available), key=lambda k: iou(box, ground_truth[k]))
        if iou(box, ground_truth[index]) >= .50:
            available.remove(index)
    return [k for k in sorted(available)
            if ground_truth[k][3] - ground_truth[k][1] < 32]


def iou(a,b):
    area = lambda t: (t[2]-t[0])*(t[3]-t[1])
    inter = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/(area(a)+area(b)-inter)


def main():
    from PIL import Image, ImageDraw
    import torch
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2,
    )
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    annotation_path = CACHE/"instances_val2017.json"
    if not annotation_path.exists():
        download((BASE+"annotations/annotations_trainval2017.zip", CACHE/"ann.zip"))
        with zipfile.ZipFile(CACHE/"ann.zip") as archive:
            annotation_path.write_bytes(archive.read("annotations/instances_val2017.json"))
    source = json.loads(annotation_path.read_bytes())
    del source["annotations"]
    images = {im["id"]:im for im in source["images"]}
    ids = random.Random(1617).sample(sorted(images),220)
    dev, pool = ids[:20], ids[20:]
    licenses = {x["id"]:x for x in source["licenses"]}
    jobs = [(BASE+"val2017/"+images[i]["file_name"], CACHE/images[i]["file_name"]) for i in ids]
    with ThreadPoolExecutor(max_workers=12) as executor:
        list(executor.map(download,jobs))
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    torch.hub.set_dir(str(CACHE/"torch"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = fasterrcnn_resnet50_fpn_v2(weights=weights,box_score_thresh=.049).eval().to(device)
    preds = {}
    with torch.inference_mode():
        for n,i in enumerate(ids):
            with Image.open(CACHE/images[i]["file_name"]) as im:
                x = weights.transforms()(im.convert("RGB")).to(device)
            out = model([x])[0]
            keep = (out["labels"]==1) & (out["scores"]>=.05)
            preds[i] = list(zip(out["boxes"][keep].tolist(),out["scores"][keep].tolist()))
            if n%50==0:
                print("inference",n,device,flush=True)
    dump("predictions.json",preds)
    def score(i):
        return sum(b[3]-b[1]<32 and p<.30 for b,p in preds[i])
    locked = {"baseline":random.Random(16).sample(sorted(pool),K),
              "proposed":sorted(pool,key=lambda i:(-score(i),i))[:K]}
    dump("locked.json",locked)
    # Pool annotations are first consulted here, after both lists are written.
    labels = json.loads(annotation_path.read_bytes())["annotations"]
    records = {}
    for i in sorted(set(sum(locked.values(),[]))):
        gt = []
        for ann in labels:
            if ann["image_id"]==i and ann["category_id"]==1 and not ann["iscrowd"]:
                x,y,w,h = ann["bbox"]
                gt.append([x,y,x+w,y+h])
        missed = verify_people(preds[i], gt)
        records[i] = dict(gt=gt,missed=missed,weak_count=score(i),source=images[i]["flickr_url"])
        dump(f"{i}.json",records[i])
    with (OUT/"selected.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.writer(f)
        writer.writerow(["method","rank","sample_id","verified","reference"])
        for method,items in locked.items():
            for rank,i in enumerate(items,1):
                writer.writerow([method,rank,i,str(bool(records[i]["missed"])).lower(),f"evidence/{i}.json"])
            print(method,sum(bool(records[i]["missed"]) for i in items),"/",K)
    published = {364884,549390,190923}
    manifest_path = Path("data_manifest.csv")
    previous = {}
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8-sig", newline="") as fp:
            previous = {row["sample_id"]: row for row in csv.DictReader(fp)}
    header = MANIFEST_COLUMNS
    with Path("data_manifest.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.writer(f)
        writer.writerow(header)
        for i in ids:
            im = images[i]
            lic = licenses[im["license"]]
            row = dict(zip(header, [i,"MS COCO",im["coco_url"],"val2017",i,
                "2026-11-30",lic["url"],"review","noncommercial educational analysis",
                "","unknown","review","original image; inference resize only",
                hashlib.sha256((CACHE/im["file_name"]).read_bytes()).hexdigest(),
                "dev" if i in dev else "pool","unknown"]))
            for field in ("license_ref", "rights_status", "approved_use",
                          "rights_checked_on", "rights_checked_by", "share_allowed",
                          "transformations", "group_id"):
                if str(i) in previous:
                    row[field] = previous[str(i)][field]
            writer.writerow([row[field] for field in header])
    for i in sorted(published.intersection(records)):
        im = images[i]
        with Image.open(CACHE/im["file_name"]) as photo:
            overlay = photo.convert("RGB")
        pen = ImageDraw.Draw(overlay)
        for b,p in preds[i]:
            if p>=.30:
                pen.rectangle(b,outline="#299cff",width=2)
        for j,b in enumerate(records[i]["gt"]):
            if j in records[i]["missed"]:
                pen.rectangle(b,outline="#ff3028",width=3)
        overlay.save(OUT/f"photo-{i}.jpg",quality=92)
    from audit_pool import audit
    audit(annotation_path)


if __name__=="__main__":
    main()
