# Project A — CNN from Scratch: CIFAR-10 Image Classifier

> **Declared project: Project A — CNN from Scratch** (Deep Learning · Practical Report 4 · Red & White Skill Education)

**Author:** Tanna Herit  ·  **GRID:** `11431`  ·  **Notebook:** [`DL_PR4A.ipynb`](DL_PR4A.ipynb) ( [HTML export](DL_PR4A.html) )

---

## 1. Overview
A complete CNN pipeline on CIFAR-10, written in TensorFlow/Keras: data exploration, convolution/padding/stride experiments, pooling, LeNet-5, a custom CNN trained with callbacks, data augmentation, transfer learning with MobileNetV2 (feature extraction + fine-tuning) and a residual block. Everything is in one notebook, `DL_PR4A.ipynb` (Task A1 → A6), and every figure below is generated and saved by the notebook into `plots/`.

## 2. Dataset — CIFAR-10
- **Source:** built into Keras — `tensorflow.keras.datasets.cifar10` (original dataset: [cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html), Canadian Institute For Advanced Research).
- **Size:** 60,000 colour images of **32×32×3** — 50,000 train (5,000 per class) and 10,000 test (1,000 per class).
- **Classes (10):** Airplane · Automobile · Bird · Cat · Deer · Dog · Frog · Horse · Ship · Truck.
- **Preprocessing:** pixels normalised with `X / 255.0`; labels one-hot encoded with `to_categorical(y, 10)`; 90/10 train–validation split of the training set.

![CIFAR-10 sample grid](plots/01_sample_grid.png)
*Figure 1 — 5 samples per class. Cat/dog and automobile/truck look alike and are the hardest pairs.*

![Pixel histograms](plots/02_pixel_histograms.png)
*Figure 2 — Pixel distribution before (0–255) and after (0–1) normalisation: same shape, smaller scale, faster and more stable training.*

## 3. Topics Covered

### 3.1 CNN vs ANN, Convolution, Padding & Strides
An MLP flattens the image and loses spatial structure; a CNN slides small shared-weight filters over the image (translation invariance, far fewer parameters). The notebook performs a **manual convolution** with `scipy.signal.convolve2d`, compares **VALID vs SAME** padding and **stride 1 vs 2** (output shapes checked against the formula), and shows **16 feature maps** from one `Conv2D` layer.

| Setting (32×32 input, 3×3 kernel) | Output |
|---|---|
| VALID, stride 1 — (32−3)/1 + 1 | 30×30 |
| SAME, stride 1 | 32×32 |
| SAME, stride 2 | 16×16 |

![Manual convolution](plots/03_manual_convolution.png)
*Figure 3 — Edge-detection kernel applied manually to a greyscale CIFAR-10 image.*

![Zero padding](plots/04_zero_padding.png)
*Figure 4 — SAME padding adds a zero border (`np.pad`) so the output keeps the input size.*

![16 feature maps](plots/05_feature_maps_16.png)
*Figure 5 — The 16 feature maps of a single `Conv2D(16, 3×3)` layer shown in a 4×4 grid.*

**Pooling & Flatten:** MaxPooling keeps the strongest activation, AveragePooling smooths; both halve the maps (32×32 → 16×16). Flatten turns (16, 16, 16) into a 4096-vector for the Dense head.

![Pooling comparison](plots/06_pooling_comparison.png)
*Figure 6 — Feature maps before pooling, after MaxPooling and after AveragePooling.*

### 3.2 LeNet-5
Built exactly to specification: `Conv(6,5×5,tanh) → AvgPool → Conv(16,5×5,tanh) → AvgPool → Flatten → Dense(120) → Dense(84) → Dense(10)` — **62,006 parameters**, with the parameter count verified by hand for Conv(6), Conv(16) and Dense(120). It established the Conv→Pool→…→Dense pattern, but uses tanh, average pooling and 5×5 filters, unlike modern CNNs (ReLU, max pooling, stacked 3×3).

The **custom CNN** (VGG-style: 2×Conv32 → Pool → 2×Conv64 → Pool → Conv128 → GlobalAveragePooling → Dense256 → Dense10) has **175,018 parameters (< 2M)**. Two conv layers before each pooling layer build a richer feature hierarchy at each scale.

### 3.3 Backpropagation in CNN
Dense-layer gradients are the same as in an MLP; conv-kernel gradients come from correlating the upstream gradient with the local input patch; **MaxPooling passes the gradient only to the max location (max-location switch)**, AveragePooling splits it equally, and Flatten just reshapes it. The CNN is trained with **Adam + categorical cross-entropy**, `EarlyStopping(patience=10, restore_best_weights=True)` and `ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-6)`.

![Training curves](plots/07_training_curves_cnn.png)
*Figure 7 — Training vs validation loss/accuracy. Red dashed line = EarlyStopping epoch, grey dashed lines = learning-rate reductions.*

![Confusion matrix](plots/08_confusion_matrix.png)
*Figure 8 — 10×10 confusion matrix on the test set; the most confused pairs are visually similar classes.*

![Misclassified images](plots/09_misclassified.png)
*Figure 9 — 10 misclassified test images with true and predicted labels.*

### 3.4 Data Augmentation
Random rotation, shifts, zoom and horizontal flips show the model a different version of every image each epoch — a strong regulariser that reduces overfitting. Two methods are compared: `ImageDataGenerator` and Keras preprocessing layers (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomTranslation`) placed inside the model.

![Augmentation grid](plots/10_augmentation_grid.png)
*Figure 10 — One CIFAR-10 image and 9 random augmentations of it.*

![Augmentation comparison](plots/11_augmentation_comparison.png)
*Figure 11 — Training/validation curves without vs with augmentation (4 lines per plot); the augmented model shows a smaller train–validation gap.*

### 3.5 Transfer Learning — Feature Extraction & Fine-Tuning
**MobileNetV2** (ImageNet weights) is used on CIFAR-10 images resized to 96×96 (resized batch-by-batch with `tf.data` to save memory).
- **Feature Extraction:** base frozen, only the new `GlobalAveragePooling → Dense(128) → Dense(10)` head is trained (20 epochs, Adam 1e-3).
- **Fine-Tuning:** top 30 base layers unfrozen and trained 10 more epochs at a very low learning rate (Adam 1e-5) so the pre-trained weights are only nudged.

![Fine-tuning curves](plots/12_finetuning_curves.png)
*Figure 12 — Feature-extraction history followed by fine-tuning (black dashed line = fine-tuning starts).*

### 3.6 Residual Connection (non-linear architecture)
A minimal residual block built with the Keras Functional API: a 1×1-conv shortcut is **added** to the output of two 3×3 convs, followed by ReLU. Skip connections let gradients bypass layers, solving the vanishing-gradient problem in very deep networks — the core idea of **ResNet** (He et al., 2016).

## 4. Results — 6-Model Comparison
*(This table is written automatically by the last cells of the notebook.)*

<!-- RESULTS_START -->
| Model | Architecture | Augmentation | Transfer Learning | Test Accuracy | Parameters |
|---|---|---|---|---|---|
| LeNet-5 | LeNet-5 (tanh, AvgPool) | No | No | 53.37% | 62,006 |
| CNN Scratch No Aug | Custom CNN (3 conv blocks + GAP) | No | No | 76.34% | 175,018 |
| CNN Scratch + Aug | Custom CNN (3 conv blocks + GAP) | Yes — ImageDataGenerator | No | 83.64% | 175,018 |
| CNN + Keras Aug Layers | Custom CNN + RandomFlip/Rotation/Zoom/Translation | Yes — Keras layers | No | 79.01% | 175,018 |
| MobileNetV2 Feature Extraction | MobileNetV2 (frozen) + Dense head | No (resize only) | Yes — Feature Extraction | 85.36% | 2,423,242 |
| MobileNetV2 Fine-Tuned | MobileNetV2 (top 30 layers unfrozen) + Dense head | No (resize only) | Yes — Fine-Tuning | 86.61% | 2,423,242 |
<!-- RESULTS_END -->

![Results table](plots/13_results_table.png)
*Figure 13 — Model comparison with the best test accuracy highlighted.*

**Effort vs accuracy:** LeNet-5 is the cheapest but weakest; the custom CNN is a large jump; augmentation adds accuracy for free (only slower epochs); MobileNetV2 feature extraction gives high accuracy in only 20 epochs; fine-tuning adds the final gain at the cost of more compute.


## 6. Repository Structure
```
DL_PR4A/
├── DL_PR4A.ipynb        # complete notebook (Tasks A1–A6)
├── DL_PR4A.html         # HTML export of the executed notebook
├── cifar10_cnn.h5       # trained CNN (scratch + augmentation)
├── requirements.txt
├── README.md
└── plots/               # all figures used above (01 … 13)
```

## 7. How to Run
```bash
pip install -r requirements.txt
jupyter notebook DL_PR4A.ipynb      # Kernel → Restart & Run All
jupyter nbconvert --to html DL_PR4A.ipynb
```
CIFAR-10 is downloaded automatically by Keras on first run. MobileNetV2 (ImageNet) weights are also downloaded automatically, so an internet connection is needed once. A GPU is recommended (Google Colab works) for the 100-epoch CNN runs and MobileNetV2.

## 8. Tools Used
Python 3 · TensorFlow 2.x / Keras · NumPy · SciPy (`convolve2d`) · scikit-learn (confusion matrix) · pandas · Matplotlib · Jupyter Notebook
