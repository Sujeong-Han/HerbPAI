# Adapting HerbPAI to your collection (fine-tuning)

If the default model does not work well on your herbarium images, you can train it further on about 100 images whose labels you have corrected. No programming is needed: copy and paste the commands below.

## Check first

Run the default model on about 20 images. If you are happy with the results, you do not need fine-tuning.

```bash
python detect_dual.py --weights best.pt --source my_images --name check
```

## What you need

- **About 100 original specimen images.** Use the originals, not images already processed by HerbPAI. Include a variety of the images that fail.
- **A computer with an NVIDIA GPU.** Only step 3 (training) needs it. Steps 1 and 2 work on an ordinary laptop.
- **HerbPAI installed** as described in the [manual](MANUAL_EN.md). Then run this once in the HerbPAI folder:

```bash
git pull
git lfs pull
pip install -r requirements.txt
```

## Step 1. Draft the labels

Replace `my_images` with the folder that holds your original images.

```bash
python finetune.py prelabel --source my_images --data my_data
```

This saves the boxes found by the current model. Your original folder is not changed.

```
my_data/
├── images/       copies of your images
├── labels/       labels for you to correct
├── prelabels/    the drafts, kept for reference (do not edit)
└── classes.txt   the 12 class names (do not edit)
```

## Step 2. Correct the labels

These instructions use **LabelImg**, a free program.

**Install it (once).** LabelImg can crash while drawing boxes on recent Python versions, so install it in its own Python 3.9 environment.

```bash
conda create -n labelimg python=3.9 -y
conda activate labelimg
pip install labelImg
```

**Start it.** Run this in the HerbPAI folder. It connects the images, the class list and the label folder in one go.

```bash
conda activate labelimg
labelImg my_data/images my_data/classes.txt my_data/labels
```

**Correct the boxes.** The boxes from step 1 appear on each image. Check that the save-format button on the left shows `YOLO`, then go through the images.

- Move or resize boxes that are in the wrong place.
- Select false boxes and delete them (`Delete`).
- **Draw boxes that are missing** (`W`). A missing box teaches the model that nothing is there.
- Save (`Ctrl+S`, or `Cmd+S` on a Mac), then go to the next image (`D`). `A` goes back.

When you are done, close LabelImg and return to the HerbPAI environment.

```bash
conda activate herbpai
```

Do not add or rename classes. HerbPAI finds the plant by the class name `Specimen`.

**Using another program?** Any tool that saves rectangular boxes in YOLO format will do. Keep the class order exactly as in `my_data/classes.txt`, and put the finished `.txt` files, named like the images, in `my_data/labels`. If you use a web service, first check that your images will not become public.

## Step 3. Train and compare

```bash
python finetune.py train --data my_data
```

This one command:

1. checks the labels for errors;
2. splits the images into training (60%), validation (20%) and test (20%) sets;
3. scores the original model;
4. fine-tunes it;
5. scores the new model and compares the two.

Test images are never used for training. The split is saved in `split.json` and reused in later runs. Images added later go to the training set only.

## Step 4. Use the new model

The results are in `my_data/runs/finetune/`. Later runs create new folders: `finetune2`, `finetune3`, and so on.

| File | Content |
|---|---|
| `herbpai_finetuned.pt` | the new model |
| `comparison.csv` | scores before and after |

If `mAP50-95` went up, try the new model. Scores range from 0 to 1, and higher is better.

```bash
python detect_dual.py --weights my_data/runs/finetune/herbpai_finetuned.pt --source my_images --name result
```

If the score did not go up, keep using `best.pt`. With few test images a small difference may be due to chance, so look at the output images as well.

## Troubleshooting

| Message or symptom | What to do |
|---|---|
| `only a Git LFS pointer` | Run `git lfs install`, then `git lfs pull`. |
| `No module named 'pkg_resources'` | Run `pip install "setuptools<81"`. |
| `No NVIDIA GPU found` | Copy `my_data` to a computer with a GPU and run step 3 there. |
| `CUDA out of memory` | Add `--batch-size 2` to the step 3 command. |
| `has no label file` | Check that the image has a `.txt` file in `my_data/labels`. An image without boxes still needs an empty one. |
| `No label file has been changed` | Check that you saved your changes in step 2, and that they went to `my_data/labels`. |
| `no longer matches the model` | The class order has changed. Check that you started the tool exactly as shown in step 2, and re-check the classes of boxes you already saved. |
| The score did not improve | Add more corrected images, or add `--train-all` to train the whole model. |

To add images, run step 1 again. Images that already have labels are not overwritten. Then repeat step 2.
