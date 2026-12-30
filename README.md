# 2024 Lost and Found using CLIP: Upgraded and Revamped!

This is a recreation of my [2020 lost and found system](https://github.com/sriyaadiraju/2020-Lost-and-Found-using-GANs-Major-Project), built after I learned that CLIP could do the matching better and much more simply.

**The problem:** someone loses an item and describes it in words ("a black backpack with a red stripe"). Someone else finds an item and uploads a photo. The system has to match the description to the right photo.

**2020 version:** there was no simple way to compare text with a photo, so I generated an image from the description (LSTM text encoder + attention GAN) and compared it to the found photos with a CNN.

**This version:** CLIP (OpenAI, 2021) is trained on hundreds of millions of image and caption pairs, so it puts text and images **in the same space**. The description is compared to the photos directly, with no image generation and no training.

```
"a black backpack with a red stripe"  -> CLIP text encoder  -> vector
found item photos                      -> CLIP image encoder -> vectors
cosine similarity                      -> ranked list of the closest photos
```

## Dataset
[MS-COCO 2017](https://cocodataset.org) (Lin et al., 2014): everyday photos, each with about 5 human-written captions.

- **Classes used:** umbrella and backpack (common lost items), same selection as the 2020 version
- **Found item photos:** the same 200 held-out test images as 2020
- **Lost item descriptions:** the first COCO caption of each test image
- **Download:** annotations from http://images.cocodataset.org/annotations/annotations_trainval2017.zip, `prepare_data.py` downloads the images by URL

The images aren't stored in this repo. COCO annotations are licensed CC BY 4.0, images belong to their Flickr owners under their own licenses.

## What's new compared to 2020
| | 2020 | This version |
|---|---|---|
| Text to photo | Generate an image with a GAN, then compare images | Compare text and photos directly |
| Training | LSTM + attention GAN trained on ~1.8k images | None, pretrained CLIP |
| Moving parts | Text encoder, generator, 2 discriminators, ResNet-50 | One model |
| Search with a photo of the lost item | No | Yes |
| Found photos indexed once and reused | No | Yes |

## Files
| File | What it does |
|---|---|
| `prepare_data.py` | Picks the MS-COCO umbrella + backpack images and the 200 test photos (same code and seed as 2020) |
| `clip_match.py` | Evaluation: Recall@1/5/10 on the 200 test photos, plus a keyword baseline |
| `search.py` | The search itself: index the found photos, then search by description or by photo |

## How to run (Colab, no GPU needed)
```bash
pip install -r requirements.txt

# MS-COCO 2017 annotations in /content/Data/annotations
python prepare_data.py --coco_dir /content/Data
python clip_match.py   --coco_dir /content/Data

# search
python search.py index --photos /content/Data/lostfound_images
python search.py text  "a black backpack with a red stripe"
python search.py photo my_old_umbrella.jpg
```

## Evaluation
Same test as the 2020 version: each description is matched against the same 200 found item photos, scored with Recall@1, @5, @10 (is the right photo the top match, in the top 5, in the top 10), next to the same keyword baseline.

`clip_match.py` writes the scores to `clip_results.json`. With `--gan_results` it also writes `comparison.md`, a side by side table of the keyword baseline, the 2020 attention GAN and CLIP.

## References
- Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), 2021
- Xu et al. *AttnGAN: Fine-Grained Text to Image Generation with Attentional GANs*, CVPR 2018
- Full list of GAN papers used in the 2020 version: see the [2020 repo](https://github.com/sriyaadiraju/2020-Lost-and-Found-using-GANs-Major-Project#references)
- Lin et al. *Microsoft COCO: Common Objects in Context*, 2014
