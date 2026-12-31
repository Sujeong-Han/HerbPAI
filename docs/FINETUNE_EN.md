# HerbPAI fine-tuning guide

> To decide whether fine-tuning is needed, read [Applying HerbPAI to a new collection](NEW_DATA_EN.md) first. It also explains the terms used here.

If the same detection errors recur in a new collection, you can correct the bounding boxes and train the model further. No programming knowledge is needed. Every step starts with this command:

```bash
python finetune.py
```

It shows a menu and tells you what to do next. You can stop at any time and run it again to continue.

| Step | What happens | Computer |
|---|---|---|
| 1 | You add images, and the model proposes bounding boxes | any laptop |
| 2 | You correct the wrong bounding boxes | any laptop |
| 3 | The model is fine-tuned, and its performance is compared before and after | NVIDIA GPU recommended (a CPU works, but slowly) |

## Before you start

**Put the images for training in one folder.** Use the **originals**, not images already processed by HerbPAI. There is no fixed number, but the types of recurring errors should be well represented. You need at least 5 images, and the more you have, the more reliable the scores are.

**Prepare the programs (once).** Install HerbPAI as described in the [manual](MANUAL_EN.md), then run this in the HerbPAI folder:

```bash
conda activate herbpai
git pull
git lfs pull
pip install -r requirements.txt
```

LabelImg, the program for correcting boxes, is installed separately:

```bash
conda create -n labelimg python=3.9 -y
conda activate labelimg
pip install labelImg
conda activate herbpai
```

## Step 1. Add your images

```bash
python finetune.py
```

When it asks for a folder, **drag your image folder into the terminal window** and press Enter. The model draws boxes and saves them in `my_data`. Your original images are not changed.

You then see this menu:

```
40 images in .../my_data
0 of them have corrected boxes

  1  Add more images
  2  Correct the boxes in LabelImg
  3  Train and compare (a GPU is recommended)
  4  Add a new name (for objects that no existing name describes)
  q  Quit
```

## Step 2. Correct the boxes

Choose **2** to open LabelImg, and correct the boxes as in this example.

![Boxes drawn by the model, and after correction](images/finetune_labels.webp)

On the left, the model mistook the grid in the background for a `Ruler` and a `Color_palette`. Those boxes were deleted, and the colour charts were redrawn at their real size.

| To do this | Do this in LabelImg |
|---|---|
| Delete a wrong box | click it and press `Delete` |
| Move or resize a box | drag the box or a corner |
| **Draw a missing box** | press `W`, drag, and choose a name |
| Change a wrong name | click the box and press `Ctrl+E` (`Cmd+E` on a Mac) |
| Save | `Ctrl+S` (`Cmd+S` on a Mac) |
| Next / previous image | `D` / `A` |

Please note:

- **Draw the missing boxes too.** Elements without a box are learned as background.
- Save every image you correct.
- Check that the save format on the left is `YOLO`.
- Choose names from the list. If none fits, use option 4 of the menu to [add a new name](NEW_DATA_EN.md#44-adding-a-new-class).

Close LabelImg when you are done. If the number of `corrected boxes` in the menu went up, your changes were saved.

## Step 3. Train and compare

We recommend a computer with an NVIDIA GPU. If yours has none, copy the `my_data` folder into the HerbPAI folder on a GPU computer and run `python finetune.py` there. With about ten images, a CPU is also practical: see [CPU and GPU compared](NEW_DATA_EN.md#5-cpu-and-gpu).

Choose **3**, and answer `y` if you have checked every image. Without a GPU, you are asked whether to train on the CPU. When training ends, you see the scores before and after.

| Message | What it means |
|---|---|
| `scored higher overall` | It improved. Try the new model. |
| `scored about the same` | Little changed. Keep the original model, or add more corrected images. |
| `scored lower` | It got worse. Keep the original model. |

The score (`mAP50-95`) runs from 0 to 1, and higher is better. It is measured on the 20% of images that were not used for training. With few images it can change by chance, so look at the output images as well.

## Use the new model

```bash
python detect_dual.py --weights my_data/runs/finetune/herbpai_finetuned.pt --source my_images --name result
```

Replace `my_images` with the folder you want to process. The scores are saved in `my_data/runs/finetune/comparison.csv`. Later runs create `finetune2`, `finetune3`, and so on.

## Troubleshooting

| Message or symptom | What to do |
|---|---|
| `only a Git LFS pointer` | Run `git lfs install`, then `git lfs pull`. |
| `No module named 'pkg_resources'` | Run `pip install "setuptools<81"`. |
| `LabelImg is not installed yet` | Run the LabelImg installation commands above. |
| `This computer has no screen` | LabelImg cannot open on a server. Copy `my_data` to your own computer, correct the boxes, and copy it back. |
| `No NVIDIA GPU found` | Copy `my_data` to a GPU computer and run step 3 there. To use the CPU, add `--device cpu --batch-size 2` to the command. |
| `CUDA out of memory` | Run `python finetune.py train --data my_data --batch-size 2`. |
| `No label file has been changed` | Your corrections were not saved. Check that you saved them in step 2. |
| `no longer matches the model` | The order of the names has changed. Open LabelImg through option 2 of the menu, and re-check the names of boxes you already saved. |
| `is not used in any training image` | No training image shows the new name. Add images that show the object and draw its boxes. |
| The score did not improve | Add more corrected images, or run `python finetune.py train --data my_data --train-all`. |

## More details

You can use separate commands instead of the menu. For all options, run `python finetune.py train -h`.

```bash
python finetune.py prelabel --source my_images --data my_data
labelImg my_data/images my_data/classes.txt my_data/labels
python finetune.py train --data my_data
```

- Images are split into training (60%), validation (20%) and test (20%) sets, saved in `split.json`. The test images stay the same in later runs, and images added later are used for training only.
- You can use another labelling program. Save in YOLO format and keep the names in exactly the order of `my_data/classes.txt`. If you use a web service, first check that your images will not become public.
