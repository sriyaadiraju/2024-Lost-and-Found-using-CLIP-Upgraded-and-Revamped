# eval: CLIP description -> photo matching, Recall@1/5/10 on the same 200 test photos as 2020
# usage: python clip_match.py --coco_dir /content/Data [--gan_results matching_results.json]
import os
import re
import json
import argparse

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.utils as vutils
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

CLASSES = ["umbrella", "backpack"]


def load_test_items(coco_dir):
    with open(os.path.join(coco_dir, "lostfound_split.json")) as f:
        return json.load(f)["test"]


def encode_images(model, processor, paths, device, batch_size=32):
    feats = []
    for i in range(0, len(paths), batch_size):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            feats.append(model.get_image_features(**inputs))
    return F.normalize(torch.cat(feats), dim=1)


def encode_texts(model, processor, texts, device, batch_size=64):
    feats = []
    for i in range(0, len(texts), batch_size):
        inputs = processor(text=texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            feats.append(model.get_text_features(**inputs))
    return F.normalize(torch.cat(feats), dim=1)


def recall_at_k(ranks, ks=(1, 5, 10)):
    ranks = np.array(ranks)
    return {f"R@{k}": float(np.mean(ranks < k)) for k in ks}


def keyword_baseline(test_items, ks=(1, 5, 10)):
    # no model: filter by "umbrella"/"backpack" then random order (same as 2020)
    out = {f"R@{k}": [] for k in ks}
    by_class = {c: sum(1 for it in test_items if it["label"] == i) for i, c in enumerate(CLASSES)}
    for it in test_items:
        words = set(re.findall(r"[a-z]+", it["captions"][0].lower()))
        hits = [c for c in CLASSES if c in words or c + "s" in words]
        if len(hits) == 1 and CLASSES.index(hits[0]) == it["label"]:
            n = by_class[hits[0]]
        elif len(hits) == 1:
            n = None   # wrong category -> never found
        else:
            n = len(test_items)
        for k in ks:
            out[f"R@{k}"].append(0.0 if n is None else min(k / n, 1.0))
    return {k: float(np.mean(v)) for k, v in out.items()}


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_items = load_test_items(args.coco_dir)
    image_dir = os.path.join(args.coco_dir, "lostfound_images")
    paths = [os.path.join(image_dir, it["file_name"]) for it in test_items]

    model = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.clip_model)

    img_feats = encode_images(model, processor, paths, device)
    txt_feats = encode_texts(model, processor, [it["captions"][0] for it in test_items], device)

    sims = txt_feats @ img_feats.T  # rows = descriptions, cols = photos
    order = torch.argsort(sims, dim=1, descending=True).cpu().numpy()
    ranks = [int(np.where(order[i] == i)[0][0]) for i in range(len(test_items))]

    results = {"model": args.clip_model, "n_test": len(test_items),
               "clip": recall_at_k(ranks), "keyword_baseline": keyword_baseline(test_items)}
    print(json.dumps(results, indent=2))
    with open(os.path.join(args.out, "clip_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # table vs the 2020 GAN if its results file is given
    if args.gan_results and os.path.exists(args.gan_results):
        with open(args.gan_results) as f:
            gan = json.load(f)
        lines = ["| Method | R@1 | R@5 | R@10 |", "|---|---|---|---|"]
        for name, r in [("Keyword baseline", results["keyword_baseline"]),
                        ("2020: LSTM + attention GAN + ResNet-50", gan["model"]),
                        ("CLIP (" + args.clip_model.split("/")[-1] + ")", results["clip"])]:
            lines.append(f"| {name} | {r['R@1']:.2f} | {r['R@5']:.2f} | {r['R@10']:.2f} |")
        table = "\n".join(lines)
        print("\n" + table)
        with open(os.path.join(args.out, "comparison.md"), "w") as f:
            f.write(table + "\n")

    # top 5 photos for a few descriptions
    show = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])
    rows = []
    for i in range(min(6, len(test_items))):
        rows.extend(show(Image.open(paths[j]).convert("RGB")) for j in order[i][:5])
    vutils.save_image(torch.stack(rows), os.path.join(args.out, "clip_examples.png"), nrow=5)
    with open(os.path.join(args.out, "clip_examples.txt"), "w") as f:
        f.write("each row: the top 5 photos for this description\n")
        f.write("\n".join(it["captions"][0] for it in test_items[:6]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--coco_dir", default="/content/Data")
    p.add_argument("--clip_model", default="openai/clip-vit-base-patch32")
    p.add_argument("--gan_results", default=None)
    p.add_argument("--out", default=".")
    main(p.parse_args())
