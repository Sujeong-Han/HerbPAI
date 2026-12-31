# Applying HerbPAI to a new collection

HerbPAI is preprocessing software that detects and removes non-plant elements, such as labels, rulers and stamps, from herbarium specimen images and keeps the specimen region. Herbaria differ in label formats, backgrounds and imaging conditions, so some elements may not be detected in a collection that contains features absent from the original training data. In that case, the model can be adapted by annotating a small number of images and training it further (fine-tuning).

It is not necessary to annotate every image. For a collection of 1,000 images, for example, start with 30 to 50 representative images, and process the rest automatically with the adapted model.

## Terms

| Term | Meaning |
|---|---|
| Model | The file that locates each element in an image. The default model is `best.pt`. |
| Bounding box | A rectangle that marks the position of an element. |
| Class | The type of an element. There are 12 default classes. The program calls them `names`. |
| Annotation | Drawing bounding boxes and assigning classes to them. |
| Fine-tuning | Training an existing model further on new data, starting from what it has already learned. |

## Overview

Four steps, CHECK, USE, TRY and ADAPT, determine whether fine-tuning is needed.

| Step | Description | Performed by |
|---|---|---|
| CHECK | Compare the new images with the existing examples by eye. | user |
| USE | If they are similar, use the default model as it is. | HerbPAI |
| TRY | If this is unclear, process about ten images and inspect the results. | HerbPAI, user |
| ADAPT | If there are clearly new elements, or if the same error recurs, fine-tune the model. | see below |

ADAPT consists of the following steps.

| Order | Description | Performed by |
|---|---|---|
| 1. Image selection | Select training images, mainly those in which errors recur. | user |
| 2. Automatic annotation | The existing model proposes bounding boxes and classes. | HerbPAI |
| 3. Annotation review | Correct wrong bounding boxes and classes. | user |
| 4. Fine-tuning and evaluation | Train on the corrected annotations and compare performance before and after. | HerbPAI |
| 5. Full processing | Process all images with the adapted model. | HerbPAI |

## 1. CHECK: compare with the existing examples

Compare your images with the examples in the [README](../README.md) and look for differences in:

- the background (a grid, a dark board, wide empty scan margins);
- labels or notes of a new kind (newspaper strips, handwritten slips);
- the shape, position and direction of rulers and colour charts;
- the position of stamps and numbers.

## 2. USE: apply the default model

```bash
python detect_dual.py --weights best.pt --source new_images --name new_result
```

Replace `new_images` with the folder that contains your images. The results are saved in `runs/detect/new_result`.

## 3. TRY: pilot inspection

Select about ten images that cover the variety in the collection and place them in a folder called `try_images`. If they come from several herbaria, include a few from each.

```bash
python detect_dual.py --weights best.pt --source try_images --name try
```

Inspect the results in `runs/detect/try`. This is a visual check for recurring errors, not a quantitative evaluation.

| Observation | Recommended action |
|---|---|
| All non-plant elements are removed | use the default model (USE) |
| Errors occur in only one or two images | correct those by hand and use the default model |
| Labels or notes remain in several images | fine-tune (ADAPT) |
| Plants are erased or cut off | fine-tune (ADAPT) |

## 4. ADAPT: fine-tuning

The command below opens a menu that covers every step from adding images to training. See the [fine-tuning guide](FINETUNE_EN.md) for installation and a description of each screen.

```bash
python finetune.py
```

### 4.1 Selecting training images

The number of images needed depends on the collection, and there is no fixed requirement. We suggest starting with 30 to 50 and adding more if the results call for it.

- Give priority to images in which errors recurred during TRY.
- Include some images that were processed correctly. This reduces the loss of performance on elements that the model already detects well.
- The program requires at least 5 images, but evaluation results based on few images are not reliable.

### 4.2 Reviewing the annotations

The automatic bounding boxes are drafts, so every image must be reviewed. Choose **2** in the menu to open LabelImg, which shows the images with their bounding boxes.

| Situation | Action |
|---|---|
| A bounding box is in the wrong place | click it and press `Delete` |
| A bounding box has the wrong size | drag its corners |
| A bounding box is missing | press `W`, draw it and select a class |
| The class is wrong | click the box and press `Ctrl+E` (`Cmd+E` on a Mac) to change it |
| The image is finished | save with `Ctrl+S` (`Cmd+S` on a Mac) and press `D` for the next image |

Check the following points:

- Every element to be removed must have a bounding box. Elements without one are learned as background.
- The whole mounting sheet must have one `Specimen` bounding box. Delete any `Specimen` box on empty space outside the sheet.
- Do not annotate the tape that holds the plant. Removing it would also remove the plant information underneath.

### 4.3 Assigning classes

First check whether one of the 12 default classes applies.

| Element | Class |
|---|---|
| the whole mounting sheet that bears the plant | `Specimen` |
| specimen label with the species, locality and date | `Specimen_label` |
| determination labels or notes added later | `Annotation_label` |
| stamp of the institution | `Institutional_stamp` |
| stamped or handwritten accession number | `DB_stamp` |
| barcode | `Barcode` |
| colour chart | `Color_palette` |
| ruler (for a colour chart with a scale, assign both `Color_palette` and `Ruler`) | `Ruler` |
| photo, envelope, map, tag | `Photo`, `Envelope`, `Map`, `Tag` |

### 4.4 Adding a new class

If none of the default classes describes an element, you can define a new one. Choose **4** in the menu and enter the class name.

1. Add a class only if no default class applies.
2. Do not use spaces in the name (for example `Newspaper`, `Plastic_bag`).
3. Always assign the same class to the same kind of element. If names such as `Newspaper` and `News` are mixed, they are learned as different classes.
4. Prepare enough images that contain the element. A new class needs more examples than an existing one.

What the model has learned about the 12 default classes is kept as the starting point for fine-tuning. Elements detected as a new class are also removed from the output images. Do not change the order of the existing classes in `classes.txt`.

> **Example: newspaper strips.** Suppose that newspaper strips with writing on them are wrongly detected as `Photo`. Add a `Newspaper` class with option 4, change the class of the affected bounding boxes to `Newspaper` with option 2, and fine-tune the model with option 3. The adapted model then detects newspaper strips in later images as `Newspaper` and removes them.

### 4.5 Checking the results and processing all images

1. Compare the performance scores before and after fine-tuning. The new model is saved as `my_data/runs/finetune/herbpai_finetuned.pt`.
2. Process the images from TRY again with the new model and compare the results by eye.
3. Process a few images from your earlier collections to check that performance is maintained. If the results are worse, keep using `best.pt` for those collections.
4. If the results are satisfactory, process all images.

   ```bash
   python detect_dual.py --weights my_data/runs/finetune/herbpai_finetuned.pt --source new_images --name final
   ```

5. If new errors recur, add the affected images to the training data and repeat the procedure from 4.2.

## 5. CPU and GPU

Fine-tuning is possible on both a CPU and a GPU, and the procedure is the same. The difference is the training time.

| Task | CPU (ordinary laptop) | NVIDIA GPU |
|---|---|---|
| Image processing, automatic annotation | possible | possible (faster) |
| Annotation review | possible | not needed (done on a personal computer with a screen) |
| Fine-tuning | possible, but slow | recommended |
| Training command | `python finetune.py train --data my_data --device cpu --batch-size 2` | `python finetune.py train --data my_data` |
| Suitable scale | a trial with about ten images | dozens of images or more |

Fine-tuning with 10 images (6 for training) took about 13 minutes on a server with 2 CPU cores. At the same speed, we estimate up to about 5 hours for 100 images. The actual time depends on the computer.

For larger numbers of images, we recommend reviewing the annotations on a personal computer and then copying the `my_data` folder to a GPU computer for training. Macs have no NVIDIA GPU, so they train on the CPU.

## 6. Frequently asked questions

**Is fine-tuning needed every time there are new images?**
No. The adapted model is saved as a file and can be reused. Fine-tune again only when new elements appear or the same error recurs.

**Does fine-tuning retrain the model from scratch?**
No. It starts from what the existing model has learned and trains only on the new data. The original training images are not needed.

**Are the original images changed?**
No. All steps work on copies, and the original images remain unchanged.
