# picks the COCO umbrella/backpack images + makes the 200 photo test set
# same code and seed as the 2020 project so the test photos match
# usage: python prepare_data.py --coco_dir /content/Data
import os
import json
import random
import argparse
import urllib.request

CLASSES = ["umbrella", "backpack"]


def load_coco_subset(instances_json, captions_json, classes=CLASSES, per_class=1000, seed=42):
    from pycocotools.coco import COCO

    coco = COCO(instances_json)
    coco_caps = COCO(captions_json)
    random.seed(seed)

    items, seen = [], set()
    for label, cls in enumerate(classes):
        cat_ids = coco.getCatIds(catNms=[cls])
        img_ids = coco.getImgIds(catIds=cat_ids)
        img_ids = [i for i in img_ids if i not in seen]      # some images have both
        img_ids = random.sample(img_ids, min(per_class, len(img_ids)))
        for info in coco.loadImgs(img_ids):
            caps = [a["caption"] for a in coco_caps.loadAnns(coco_caps.getAnnIds(imgIds=info["id"]))]
            items.append({"id": info["id"], "file_name": info["file_name"], "url": info["coco_url"],
                          "label": label, "captions": caps})
            seen.add(info["id"])
    return items


def split_items(items, n_test=200, seed=42):
    random.seed(seed)
    items = items[:]
    random.shuffle(items)
    return items[n_test:], items[:n_test]


def download_images(items, image_dir):
    os.makedirs(image_dir, exist_ok=True)
    for it in items:
        path = os.path.join(image_dir, it["file_name"])
        if not os.path.exists(path):
            urllib.request.urlretrieve(it["url"], path)


def main(args):
    split_path = os.path.join(args.coco_dir, "lostfound_split.json")
    if os.path.exists(split_path):
        print("reusing", split_path)   # e.g. made by the 2020 train.py
        with open(split_path) as f:
            d = json.load(f)
        train_items, test_items = d["train"], d["test"]
    else:
        ann = os.path.join(args.coco_dir, "annotations")
        items = load_coco_subset(os.path.join(ann, "instances_train2017.json"),
                                 os.path.join(ann, "captions_train2017.json"), per_class=args.per_class)
        train_items, test_items = split_items(items, n_test=args.n_test)
        with open(split_path, "w") as f:
            json.dump({"train": train_items, "test": test_items}, f)
        print("saved", split_path)

    # only need test photos, no training
    download_images(test_items, os.path.join(args.coco_dir, "lostfound_images"))
    print(f"{len(test_items)} found photos ready")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--coco_dir", default="/content/Data")
    p.add_argument("--per_class", type=int, default=1000)
    p.add_argument("--n_test", type=int, default=200)
    main(p.parse_args())
