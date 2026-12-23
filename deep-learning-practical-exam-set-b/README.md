# Deep Learning Practical Exam: Set B

## Project overview
Five small Deep Learning projects in one notebook.

## Steps covered
1. ANN: breast cancer classification
2. OpenCV: image preprocessing pipeline
3. CNN: Fashion-MNIST classification
4. RNN: IMDB sentiment with an LSTM
5. Transformers: sentiment analysis and Named Entity Recognition

## Datasets
- [Breast Cancer Wisconsin](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) (loaded from scikit-learn)
- Sample photos from [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html)
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
- [IMDB reviews](https://ai.stanford.edu/~amaas/data/sentiment/). This run used: public CSV copy of IMDB (own split, seed 42)
- 20 product reviews written for Step 5

## How to run
```bash
pip install -r requirements.txt
jupyter notebook DeepLearning_Practical_Exam_SetB.ipynb
```
Then choose Restart and Run All.

## Results
| Step | Task type | Dataset | Key metric | Result |
|---|---|---|---|---|
| ANN | Binary classification | Breast Cancer Wisconsin, 569 rows | Accuracy | 95.61% |
| OpenCV | Preprocessing | 5 sample photos | N/A | Completed |
| CNN | Image classification | Fashion-MNIST, 20k train / 4k test | Accuracy | 88.35% |
| RNN (LSTM) | Text classification | IMDB, 10k train / 5k test | Accuracy | 78.84% |
| Transformer | Inference | 20 written reviews | Accuracy on 16 clear reviews | Not run yet |

## Video
Video link: *add your Google Drive or unlisted YouTube link here*
