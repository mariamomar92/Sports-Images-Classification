# Sports Image Classifier (VGG16 — Transfer Learning)

A convolutional neural network that classifies sports images into six categories:
**Basketball, Football, Rowing, Swimming, Tennis, Yoga.**

The model uses **transfer learning**: a [VGG16](https://arxiv.org/abs/1409.1556) backbone
pretrained on ImageNet (frozen) with a small classifier head trained on this dataset. On ~1681
training images it reaches **~92% validation accuracy** — training VGG16 from scratch on a dataset
this small collapses to the majority class, so transfer learning is what makes it work.

## Results

Validation set (337 held-out images):

| Metric | Score |
|--------|-------|
| Accuracy | 0.92 |
| Macro F1 | 0.91 |
| Weighted F1 | 0.92 |

Per-class F1: Yoga 0.98, Swimming 0.98, Rowing 0.91, Football 0.89, Tennis 0.87, Basketball 0.83.
The weakest classes (Basketball, Tennis) are also the ones with the fewest training images.

## Dataset

| Split | Count | Labels |
|-------|-------|--------|
| Train | 1681  | In the filename prefix, e.g. `Tennis_001.jpg` |
| Test  | 688   | None (unlabeled, filenames like `9.jpg`) |

The test set has no labels, so accuracy is measured on a stratified validation split held out
from the training data, and the test set gets a predictions CSV.

Expected layout (folder names are case-sensitive on Linux/Mac):

```
Train/   # 1681 labeled images (filename prefix is the class)
Test/    # 688 unlabeled images
```

### Getting the data

The image folders aren't stored in this repo. The dataset comes from the Kaggle competition
[**[NN'23] Sports Image Classification**](https://www.kaggle.com/competitions/nn23-sports-image-classification/data)
(FCIS ASU 2023). Download it from there and extract it so that the `Train/` and `Test/` folders
sit next to the notebook.

Via the Kaggle CLI:

```bash
kaggle competitions download -c nn23-sports-image-classification
unzip nn23-sports-image-classification.zip
```

Then make sure the extracted layout matches the paths in the notebook's config cell
(`TRAIN_DIR = "Train"`, `TEST_DIR = "Test"`), adjusting if Kaggle nests the folders differently.
The `outputs.csv` the notebook produces is the competition submission file.

## Usage

```bash
pip install -r requirements.txt
jupyter notebook sports_classifier.ipynb
```

Run the cells top to bottom. The first run downloads the VGG16 ImageNet weights (~55 MB) and caches
the decoded images to `cache/*.npy`; later runs are faster. The trained model is saved to
`sports_vgg16_tl.keras` and reloaded automatically if present.

## How it works

1. Load each image, resize it to 128x128, and cache the arrays.
2. Split the labeled data into train / validation (stratified).
3. Compute class weights to handle the class imbalance.
4. Build the model: frozen pretrained VGG16 + `GlobalAveragePooling -> Dense(256) -> Dense(6)`.
5. Train only the head, with light augmentation, class weights, and early stopping.
6. Optionally fine-tune the top conv block at a low learning rate for a small extra boost.
7. Report validation accuracy, a per-class report, and a confusion matrix.
8. Predict the unlabeled test set and write `outputs.csv` (`image_name, label, label_name`).

## Possible next steps

**Fine-tuning the backbone.** The pretrained VGG16 is currently frozen and only the head is trained. Unfreezing the top conv block and training a little more at a very low learning rate can add a few points, the early layers hold generic features worth keeping, while the top block can adapt to sports images, and the tiny learning rate (plus early stopping) keeps it from overfitting the small dataset.

**More data for weak classes.** Basketball and Tennis have the fewest training images and the lowest scores, so adding or augmenting those is the most direct way to close the gap.

## Repo contents

| File | Purpose |
|------|---------|
| `sports_classifier.ipynb` | The full pipeline (data -> train -> evaluate -> predict). |
| `requirements.txt` | Python dependencies. |
