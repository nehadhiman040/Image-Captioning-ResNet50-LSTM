# Image Captioning using ResNet50 + LSTM (Flickr8k)

A PyTorch project that looks at an image and writes a short sentence about it. A frozen **ResNet50** extracts image features and an **LSTM** decoder generates the caption word by word. Captions can be generated with **Greedy** or **Beam Search** decoding.

**Test BLEU-4: 20.50 (Beam Search, k=3)** | **BLEU-1: 61.56** | **Token accuracy: 42.31%**

---

## How it works (in simple words)

1. **ResNet50** looks at the image and turns it into 2048 numbers (image features).
2. These features are shrunk to 256 numbers and used to set the starting memory of the **LSTM**.
3. The LSTM starts with a `<start>` word and predicts one word at a time.
4. It stops when it predicts `<end>`.

```
Image (224×224)
   │
   ▼
ResNet50 (frozen) → 2048 features
   │
   ▼
Linear → LayerNorm → ReLU → Dropout → 256
   │
   ▼
Initial hidden + cell state of LSTM (h0, c0)
   │
   ▼
<start> → LSTM (2 layers, hidden 512) → word → word → ... → <end>
```

---

## Dataset

- **Flickr8k**: 8,091 images, each with 5 captions (40,455 image-caption pairs)
- Files used: `captions.txt` and the `Images/` folder

### Split (by image, so no image appears in two sets)

| Set | Images | Captions |
|-----|-------:|---------:|
| Training | 5,663 | 28,315 |
| Validation | 1,214 | 6,070 |
| Testing | 1,214 | 6,070 |

### Preprocessing

- Captions are lowercased and punctuation is removed.
- Special tokens: `<pad>`, `<start>`, `<end>`, `<unk>`
- Words that appear fewer than **5 times** are replaced by `<unk>`.
- Vocabulary size: **2,489 words**
- Caption length: min 3, average 12.81, max 39 (all padded to 39)
- Images are resized to 224×224 and normalized with ImageNet values.

---

## Key Improvements in This Version

1. **Clean `<start>` token alignment.** Image features set the LSTM's initial states `(h0, c0)`.
2. **Feature caching.** Frozen ResNet50 features are extracted once and saved, so training is about 15–20× faster (about 13 seconds per epoch).
3. **Regularization.** LayerNorm, Dropout 0.3, embedding dropout and output dropout.
4. **Better optimization.** AdamW, ReduceLROnPlateau, gradient clipping, label smoothing and early stopping.
5. **Cleaner vocabulary.** `min_freq = 5` removes rare typos and noise.
6. **Honest evaluation.** BLEU is calculated using **all 5 reference captions** per test image.

---

## Model

| Part | Setting |
|------|---------|
| Image encoder | ResNet50 (pretrained, frozen), 2048-dim output |
| Image projection | Linear 2048→256 + LayerNorm + ReLU + Dropout(0.3) |
| Word embedding | 256-dim |
| LSTM | 2 layers, hidden size 512, dropout 0.3 |
| Output layer | Linear 512 → 2489 (vocab size) |
| Trainable parameters | 6,643,641 |

## Training Setup

| Setting | Value |
|---------|-------|
| Loss | CrossEntropyLoss (label smoothing 0.05, ignores padding) |
| Optimizer | AdamW (lr 1e-3, weight decay 1e-5) |
| Scheduler | ReduceLROnPlateau (factor 0.5, patience 2) |
| Gradient clipping | 1.0 |
| Batch size | 64 |
| Max epochs | 25 |
| Early stopping | patience 5 (stopped at epoch 13) |
| Device | CUDA GPU (Google Colab) |

The best model (lowest validation loss) is saved as `image_captioning_improved.pth` together with the vocabulary and config.

---

## Results

### Training

| Epoch | Train Loss | Val Loss |
|:-----:|:----------:|:--------:|
| 1 | 4.2642 | 3.5983 |
| 4 | 3.0926 | 3.1596 |
| 8 | 2.7413 | **3.0872** (best) |
| 10 | 2.6298 | 3.0875 |
| 13 | 2.4431 | 3.0975 |

Validation loss stopped improving after epoch 8 while train loss kept falling, so early stopping ended training at epoch 13 to avoid overfitting.

### Test scores (1,214 test images, 5 references each)

| Decoding | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 |
|----------|:------:|:------:|:------:|:------:|
| Greedy | 59.73 | 41.48 | 28.12 | 18.42 |
| Beam Search (k=3) | **61.56** | **43.48** | **30.29** | **20.50** |

Teacher-forced token accuracy: **42.31%** (the older version had 37.22%).

How to read this:
- **BLEU** compares the generated caption with the real captions. A higher score means more matching words. BLEU-1 checks single words, BLEU-4 checks 4-word phrases.
- **Beam Search** is better than Greedy because it keeps the 3 best options at each step instead of only 1.

### Example (custom image)

| Method | Caption |
|--------|---------|
| Greedy | a man in a red helmet is driving a red jeep |
| Beam-3 | a red car is being driven by a red car |

The model gets the main idea (a red vehicle) but still makes mistakes and repeats words. This is normal for a small LSTM model trained on only 8k images.

---

## Requirements

- Python 3.8+
- torch, torchvision
- numpy, pandas
- scikit-learn
- nltk
- matplotlib
- pillow

Install:

```bash
pip install torch torchvision numpy pandas scikit-learn nltk matplotlib pillow
```

---

## How to Run

The notebook `RNN_for_image_captioning_improved.ipynb` was made in **Google Colab** with a GPU.

1. Download the **Flickr8k** dataset (zip with `captions.txt` and `Images/`) and upload it to Colab.
2. Open the notebook in Google Colab and select a **GPU** runtime.
3. Run all cells in order. The notebook will:
   - mount Google Drive and extract the dataset
   - extract and cache ResNet50 features (runs only once, about 50 seconds)
   - train the LSTM and save the best model
   - show the loss graph, BLEU scores and sample captions
4. In the last cell, upload your own image to get a caption.

> Running outside Colab? Remove `from google.colab import drive, files` and change the Drive paths to local paths.

---

## Files

| File | What it is |
|------|------------|
| `RNN_for_image_captioning_improved.ipynb` | Full code: data, features, model, training, evaluation, inference |
| `image_captioning_improved.pth` | Saved best model with vocabulary (created after training) |
| `flickr8k_resnet50_features.pt` | Cached image features (created on first run) |
| `README.md` | This file |

---

## Possible Improvements

- Unfreeze ResNet50 `layer4` and fine-tune with a small learning rate.
- Add data augmentation (random flip).
- Add an **attention** mechanism so the model looks at different parts of the image.
- Use a bigger dataset such as Flickr30k or MS COCO.
- Try pretrained word embeddings (GloVe) or a Transformer decoder.
