"""Run from the lab directory with Python 3.13 and Pillow 13."""
import csv
import hashlib
import json
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageChops, ImageStat

DATA = Path("data")
E = Path("evidence")
K = 20


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def draw_scene(i):
    rng = random.Random(10000 + i)
    im = Image.new("L", (200, 96), rng.randint(200, 240))
    draw = ImageDraw.Draw(im)
    labels = []
    for slot in rng.sample(range(4), rng.randint(1, 4)):
        h = rng.randint(13, 54)
        w = max(5, int(h * rng.uniform(.31, .53)))
        x = slot * 50 + rng.randint(6, 15)
        y = rng.randint(10, 84 - h)
        mask = Image.new("L", (w, h))
        d = ImageDraw.Draw(mask)
        if rng.random() < .52:
            person = True
            mid = w // 2
            r = max(1, h // 12)
            d.ellipse((mid-r, 0, mid+r, 2*r), fill=255)
            d.line([(mid, 2*r), (mid, h*3//5)], fill=255, width=max(2,w//3))
            for side in (0, w-1):
                d.line([(mid,h//3),(side,h//2)],fill=255,width=max(1,w//5))
                d.line([(mid,h*3//5),(side,h-1)],fill=255,width=max(1,w//5))
        else:
            person = False
            d.rectangle((0,0,w-1,h//3), fill=255)
            d.line([(w//2,h//3),(w//2,h-1)],fill=255,width=max(1,w//5))
        im.paste(rng.randint(35,125), (x,y,x+w,y+h), mask)
        if person:
            a,b,c,f = mask.getbbox()
            labels.append([x+a,y+b,x+c,y+f])
    return im, labels


def candidates(im):
    mask = im.point(lambda p: 255 if p < 160 else 0)
    columns = list(mask.getprojection()[0]) + [0]
    start = None
    for end, active in enumerate(columns):
        if active and start is None:
            start = end
        if not active and start is not None:
            crop = mask.crop((start,0,end,im.height))
            a,b,c,d = crop.getbbox()
            box = (start+a,b,start+c,d)
            yield box, mask.crop(box).resize((10,20), Image.Resampling.BOX)
            start = None


def detect(im, template):
    result = []
    for box, patch in candidates(im):
        similarity = 1 - ImageStat.Stat(ImageChops.difference(template,patch)).mean[0]/255
        h = box[3]-box[1]
        score = similarity * min(1,h/32)
        result.append((box, score))
    return result


def iou(a,b):
    area = lambda t: (t[2]-t[0])*(t[3]-t[1])
    overlap = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    return overlap/(area(a)+area(b)-overlap)


def main():
    DATA.mkdir(exist_ok=True)
    (E/"images").mkdir(parents=True,exist_ok=True)
    manifest = Path("data_manifest.csv")
    header = manifest.read_text(encoding="utf8").splitlines()[0].split(",")
    truth = {}
    dev_templates = []
    with manifest.open("w",encoding="utf8",newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(header)
        for i in range(220):
            sid = f"scene-{i:03}"
            im, labels = draw_scene(i)
            path = DATA/(sid+".png")
            im.save(path)
            truth[sid] = labels
            role = "dev" if i < 20 else "pool"
            writer.writerow([sid,"Synthetic pedestrians",path.as_posix(),"v1",sid,"2026-11-30","README.md#rights","allowed","lab and illustrations","2026-11-30","Codex","yes","generated",hashlib.sha256(path.read_bytes()).hexdigest(),role,sid])
            if role == "dev":
                dev_templates.extend(p for box,p in candidates(im) if list(box) in labels)
    save_json(DATA/"labels.json",truth)
    del truth
    template = Image.new("L",(10,20))
    template.putdata([round(sum(col)/len(col)) for col in zip(*(p.get_flattened_data() for p in dev_templates))])
    pool = [f"scene-{i:03}" for i in range(20,220)]
    preds = {s:detect(Image.open(DATA/(s+".png")),template) for s in pool}
    def priority(s):
        return sum(b[3]-b[1]<32 and .30 <= score < .75 for b,score in preds[s])
    locked = {"baseline":random.Random(16).sample(pool,K),"proposed":sorted(pool,key=lambda s:(-priority(s),s))[:K]}
    save_json(E/"locked.json",locked)
    labels = json.loads((DATA/"labels.json").read_text())
    with (E/"selected.csv").open("w",encoding="utf8",newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["method","rank","sample_id","verified","reference"])
        for method, ids in locked.items():
            count = 0
            for rank,s in enumerate(ids,1):
                boxes = [b for b,v in preds[s] if v >= .75]
                missed = [b for b in labels[s] if b[3]-b[1]<32 and all(iou(b,p)<.50 for p in boxes)]
                panel = Image.open(DATA/(s+".png")).convert("RGB").resize((600,288),Image.Resampling.NEAREST)
                d = ImageDraw.Draw(panel)
                for b in boxes:
                    d.rectangle(tuple(k*3 for k in b),outline="blue",width=4)
                for b in labels[s]:
                    d.rectangle((b[0]*3+1,b[1]*3+1,b[2]*3-2,b[3]*3-2),outline="red" if b in missed else "green",width=2)
                d.text((4,3),f"{s} | missed small: {len(missed)}", fill="black")
                ref = E/"images"/(s+".png")
                panel.save(ref)
                count += bool(missed)
                writer.writerow([method,rank,s,str(bool(missed)).lower(),ref.as_posix()])
            print(method,count,"/",K)


if __name__ == "__main__":
    from coco_lab import main as run_coco
    run_coco()
