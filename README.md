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

## Results (200 test photos)
Recall@k = how often the correct photo is in the top k matches for its description. Same test photos and descriptions as the 2020 version.

| Method | R@1 | R@5 | R@10 |
|---|---|---|---|
| Keyword baseline (filter by "umbrella"/"backpack", random order) | _fill after run_ | _fill after run_ | _fill after run_ |
| 2020: LSTM + attention GAN + ResNet-50 | _fill after run_ | _fill after run_ | _fill after run_ |
| CLIP (ViT-B/32) | _fill after run_ | _fill after run_ | _fill after run_ |

## References
- Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), 2021
- Xu et al. *AttnGAN: Fine-Grained Text to Image Generation with Attentional GANs*, CVPR 2018
- Full list of GAN papers used in the 2020 version: see the [2020 repo](https://github.com/sriyaadiraju/2020-Lost-and-Found-using-GANs-Major-Project#references)
- Lin et al. *Microsoft COCO: Common Objects in Context*, 2014
