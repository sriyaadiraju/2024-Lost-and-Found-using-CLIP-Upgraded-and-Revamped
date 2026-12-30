# lost and found search: index found photos once, then search by text or by photo
#   python search.py index --photos /content/Data/lostfound_images
#   python search.py text "a black backpack with a red stripe"
#   python search.py photo my_old_umbrella.jpg
import os
import sys
import argparse

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

INDEX_FILE = "found_index.pt"
IMG_EXT = (".jpg", ".jpeg", ".png")


def load_clip(name, device):
    model = CLIPModel.from_pretrained(name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(name)
    return model, processor


def image_vectors(model, processor, paths, device, batch_size=32):
    feats = []
    for i in range(0, len(paths), batch_size):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            feats.append(model.get_image_features(**inputs))
    return F.normalize(torch.cat(feats), dim=1).cpu()


def text_vector(model, processor, text, device):
    inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        return F.normalize(model.get_text_features(**inputs), dim=1).cpu()


def build_index(args, model, processor, device):
    paths = sorted(os.path.join(args.photos, f) for f in os.listdir(args.photos) if f.lower().endswith(IMG_EXT))
    if not paths:
        sys.exit(f"no photos found in {args.photos}")
    vecs = image_vectors(model, processor, paths, device)
    torch.save({"paths": paths, "vectors": vecs, "model": args.clip_model}, args.index)
    print(f"indexed {len(paths)} found photos -> {args.index}")


def search(args, model, processor, device):
    if not os.path.exists(args.index):
        sys.exit("no index yet, run: python search.py index --photos <folder>")
    index = torch.load(args.index)

    if args.mode == "text":
        q = text_vector(model, processor, args.query, device)
    else:
        q = image_vectors(model, processor, [args.query], device)

    scores = (q @ index["vectors"].T)[0]
    top = torch.topk(scores, k=min(args.k, len(scores)))
    print(f"top {len(top.indices)} matches for: {args.query}")
    for rank, (s, i) in enumerate(zip(top.values.tolist(), top.indices.tolist()), 1):
        print(f"{rank}. {index['paths'][i]}  (similarity {s:.3f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["index", "text", "photo"])
    p.add_argument("query", nargs="?", help="description (text mode) or image path (photo mode)")
    p.add_argument("--photos", help="folder of found item photos (index mode)")
    p.add_argument("--index", default=INDEX_FILE)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--clip_model", default="openai/clip-vit-base-patch32")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, processor = load_clip(args.clip_model, device)
    if args.mode == "index":
        build_index(args, model, processor, device)
    else:
        if not args.query:
            sys.exit("give a description or an image path")
        search(args, model, processor, device)
