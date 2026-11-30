"""Recheck stored predictions using Python standard library, without inference."""
import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

from coco_lab import OUT, verify_people


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")


def audit(annotation_path=None):
    with Path("data_manifest.csv").open(encoding="utf-8-sig", newline="") as fp:
        manifest = list(csv.DictReader(fp))
    ids = [row["sample_id"] for row in manifest]
    pool = sorted(int(row["sample_id"]) for row in manifest if row["role"] == "pool")
    dev = sorted(int(row["sample_id"]) for row in manifest if row["role"] == "dev")
    if annotation_path:
        original = read_json(annotation_path)
        boxes = {key: [] for key in ids}
        for ann in original["annotations"]:
            key = str(ann["image_id"])
            if key in boxes and ann["category_id"] == 1 and not ann["iscrowd"]:
                x, y, w, h = ann["bbox"]
                boxes[key].append([x, y, x + w, y + h])
        write_json(OUT/"annotation_subset.json", {
            "source": "COCO instances_val2017.json",
            "source_sha256": hashlib.sha256(Path(annotation_path).read_bytes()).hexdigest(),
            "license": "CC BY 4.0, COCO Consortium",
            "filter": "category_id=1, iscrowd=0; xywh converted to xyxy in source order",
            "boxes": boxes,
        })
    boxes = read_json(OUT/"annotation_subset.json")["boxes"]
    predictions = read_json(OUT/"predictions.json")
    locked = read_json(OUT/"locked.json")
    score = lambda i: sum(b[3]-b[1] < 32 and .05 <= p < .30
                          for b, p in predictions[str(i)])
    assert locked["baseline"] == random.Random(16).sample(pool, 20)
    assert locked["proposed"] == sorted(pool, key=lambda i: (-score(i), i))[:20]
    records = {}
    for i in pool + dev:
        ground_truth = boxes[str(i)]
        records[str(i)] = {
            "small_person_count": sum(b[3]-b[1] < 32 for b in ground_truth),
            "missed_indices": verify_people(predictions[str(i)], ground_truth),
        }
    with (OUT/"selected.csv").open(newline="", encoding="utf8") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 40
    for method, selection in locked.items():
        selected = [r for r in rows if r["method"] == method]
        assert [int(r["sample_id"]) for r in selected] == selection
        assert [int(r["rank"]) for r in selected] == list(range(1, 21))
        for row in selected:
            key = row["sample_id"]
            detail = read_json(row["reference"])
            assert detail["gt"] == boxes[key]
            assert detail["missed"] == records[key]["missed_indices"]
            assert (row["verified"] == "true") == bool(detail["missed"])
    total = sum(bool(records[str(i)]["missed_indices"]) for i in pool)
    summary = {
        "stage": "post-selection audit; no parameter tuning",
        "pool_size": len(pool), "pool_images_with_failure": total,
        "dev_size": len(dev),
        "dev_images_with_failure": sum(bool(records[str(i)]["missed_indices"]) for i in dev),
        "k": 20,
        "baseline_hits": sum(bool(records[str(i)]["missed_indices"]) for i in locked["baseline"]),
        "proposed_hits": sum(bool(records[str(i)]["missed_indices"]) for i in locked["proposed"]),
        "random_expected_hits": 20 * total / len(pool),
        "random_zero_probability": math.comb(len(pool)-total, 20) / math.comb(len(pool), 20),
        "locked_sha256": hashlib.sha256((OUT/"locked.json").read_bytes()).hexdigest(),
    }
    write_json(OUT/"pool_verification.json", {str(i): records[str(i)] for i in pool})
    write_json(OUT/"audit_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path,
                        help="Optional original COCO annotations to rebuild the published subset")
    audit(parser.parse_args().annotations)
