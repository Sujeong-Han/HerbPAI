# When you have images from a new collection

HerbPAI **removes labels, rulers, stamps and similar objects from specimen images and keeps the plant**. It may miss objects it has never seen. When that happens, show it a few examples, **as you would show a new colleague**.

**Even with 1,000 images, you do not need to teach it all of them.** Start with 30 to 50. HerbPAI does the rest.

## The short version: five steps

| Step | What happens | Who does it? |
|---|---|---|
| 1. Just try it | Run 10 images. If they come out clean, run the rest and **you are done.** | HerbPAI |
| 2. Choose images | If the same object keeps remaining, copy 30 to 50 images into a new folder: many that went wrong, and some that worked. | you |
| 3. Correct mistakes | HerbPAI draws a box around each object and names it. You correct only what is wrong. | you |
| 4. Let it learn | HerbPAI learns from your corrections and shows the scores before and after. | HerbPAI |
| 5. Run everything | The trained HerbPAI processes all your images. | HerbPAI |

For steps 2 to 4, type the line below and follow the menu. Installation is described in the [fine-tuning guide](FINETUNE_EN.md#before-you-start).

```bash
python finetune.py
```

### How to correct mistakes

Choose **2** in the menu. A program called LabelImg opens with the images and their boxes. You correct them with the mouse.

| When | Do this |
|---|---|
| A box is in the wrong place | click it and press `Delete` |
| A box is too large or too small | drag its corners |
| An object has no box | press `W`, draw a box and choose a name |
| The name is wrong | click the box, press `Ctrl+E` (`Cmd+E` on a Mac) and choose another name |
| The image is finished | save with `Ctrl+S` (`Cmd+S` on a Mac) and press `D` for the next image |

For each image, ask: **"Does every object that should be removed have a box?"** The whole sheet that carries the plant also needs one `Specimen` box. Do not draw boxes on the tape that holds the plant.

### You decide on new names

For an object HerbPAI does not know, choose **4** in the menu and type a name.

1. If one of the 12 existing names fits, use it. Add a new one only if none does.
2. Do not use spaces (for example `Newspaper`, `Plastic_bag`).
3. Always give the same object the same name. Mixing `Newspaper` and `News` confuses HerbPAI.
4. Include several images that show the object. One or two are not enough to learn from.

> **Example: newspaper strips.** HerbPAI mistook newspaper for a `Photo`. → Create `Newspaper` with option 4. → Change the name of the newspaper boxes with option 2. → Train with option 3. → From then on, HerbPAI finds and removes newspaper by itself.

### Common questions

- **Do I have to train it every time?** No. The trained model is saved as a file that you can keep using. Train again only when another unknown object appears.
- **Does it start from scratch?** No. It keeps what it knows and learns only what is new.
- **Are my original images changed?** No. HerbPAI works on copies.
- **Do I need a GPU?** No, but with many images it makes training much faster. [More](#do-i-need-a-gpu)

---

# Details

This part gives the commands and explains how to decide. There are four steps for deciding whether HerbPAI needs to be taught.

| Step | Question | What to do next |
|---|---|---|
| 1. CHECK | Do the images look like the existing examples? | similar: USE; unsure: TRY; clearly new elements: ADAPT |
| 2. USE | – | use HerbPAI as it is |
| 3. TRY | Does it clean a few images well? | yes: USE; the same mistake recurs: ADAPT |
| 4. ADAPT | – | correct the wrong boxes and train |

## 1. CHECK: compare by eye

Put your images next to the examples in the [README](../README.md).

- Is the background different? (a grid, a dark board, wide empty scan margins)
- Are there labels or notes of a new kind? (newspaper strips, handwritten slips)
- Do the ruler or colour chart differ in shape, position or direction?
- Are stamps or numbers in unusual places?

## 2. USE: run it as it is

```bash
python detect_dual.py --weights best.pt --source new_images --name new_result
```

The results are saved in `runs/detect/new_result`.

## 3. TRY: run a few images

Choose about ten images that **cover the variety** in your collection and put them in a folder called `try_images`. If they come from several herbaria, take a few from each.

```bash
python detect_dual.py --weights best.pt --source try_images --name try
```

Look at the results in `runs/detect/try`. This is a visual check, not a measurement: you are looking for **mistakes that recur**.

| What you see | What to do |
|---|---|
| Clean results | use it as it is (USE) |
| Only one or two images are wrong | fix those by hand and use it as it is |
| Labels or notes remain in several images | train (ADAPT) |
| Plants are erased or cut off | train (ADAPT) |

## 4. ADAPT: correct and train

```bash
python finetune.py
```

The menu guides you through adding images, correcting boxes and training. See the [fine-tuning guide](FINETUNE_EN.md) for details.

### Which images should I choose?

There is no fixed number. Start with images that show the **mistakes that recurred in TRY**, and add some that already work, so that the model does not forget them. The program needs at least 5 images, but scores from only a few images are not reliable.

### Which name should I give a box?

First look for a name that fits among the 12.

| What is in the image | Name |
|---|---|
| the whole sheet that carries the plant | `Specimen` |
| label with the species, locality and date | `Specimen_label` |
| later determination labels or notes | `Annotation_label` |
| stamp of the institution | `Institutional_stamp` |
| stamped or handwritten accession number | `DB_stamp` |
| barcode | `Barcode` |
| colour chart | `Color_palette` |
| ruler; for a colour chart with a scale, draw both `Color_palette` and `Ruler` | `Ruler` |
| photo, envelope, map, tag | `Photo`, `Envelope`, `Map`, `Tag` |

- **Do not draw boxes on the tape** that holds the plant. Removing it would also remove the plant underneath.
- If empty space outside the sheet was marked as `Specimen`, delete that box.
- Give the same kind of object the same name in every image.

### If no name fits: add a new one

For example, **newspaper strips** with writing on them do not fit any of the 12 names. In that case, add a name.

1. Run `python finetune.py`, choose **4** and type the name, without spaces (for example `Newspaper`).
2. Choose **2** to open LabelImg. The new name is at the end of the list.
3. Draw boxes on the newspaper strips and give them the new name. If the model marked them with another name, change it.

Good to know:

- What the model learned about the first 12 names is kept. Only the new name is added.
- A new name needs **more examples** than an existing one. Include as many images as you can that show the object.
- Objects found under a new name are also removed from the output images.
- Do not change the order of the existing names in `classes.txt`.

### After training

1. Look at the scores before and after. The new model is `my_data/runs/finetune/herbpai_finetuned.pt`.
2. Run the images from TRY again with the new model and compare them by eye.
3. Run a few images from your earlier collections too. If they got worse, keep using `best.pt` for those. You can keep both models.
4. If you are happy with it, process all your images with the new model. Replace `new_images` with the folder that holds them.

   ```bash
   python detect_dual.py --weights my_data/runs/finetune/herbpai_finetuned.pt --source new_images --name final
   ```

5. If a new mistake recurs, correct those images, add them and train again.

## Do I need a GPU?

No. **The steps are the same; only the time differs.** A GPU matters when you train on many images.

| | CPU (ordinary laptop) | NVIDIA GPU |
|---|---|---|
| Processing images, drafting boxes | works | faster |
| Correcting boxes in LabelImg | works | not needed (servers usually have no screen, so do this on your own computer) |
| Training | works, but slowly | recommended |
| Training command | `python finetune.py train --data my_data --device cpu --batch-size 2` | `python finetune.py train --data my_data` |
| Good for | a trial with about ten images | building a real model from dozens of images or more |

We measured these times with 10 images (6 for training) on a server with 2 CPU cores. Yours will differ.

- Whole training: **about 13 minutes** (about 36 seconds per pass over the images)
- At that speed, 100 images could take **up to about 5 hours** by our estimate. Use a GPU in that case.

We suggest that you **correct the boxes on your laptop, then copy `my_data` to a GPU computer for training only**. Macs have no NVIDIA GPU, so they train on the CPU.
