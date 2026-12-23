# Summary Report: Deep Learning Practical Exam, Set B

## Tasks and datasets
The exam covers five tasks. First, an Artificial Neural Network classifies tumours as malignant or benign using the Breast Cancer Wisconsin dataset (569 patients, 30 features). Second, an OpenCV pipeline resizes, converts, denoises, thresholds and outlines five sample photos. Third, a Convolutional Neural Network classifies clothing images from Fashion-MNIST, using 20,000 training and 4,000 test images. Fourth, an LSTM classifies IMDB movie reviews as positive or negative, using 10,000 training and 5,000 test reviews. Fifth, pre-trained Hugging Face pipelines perform sentiment analysis and Named Entity Recognition on sentences written for the exam.

## Concepts learned
The key idea across the exam is that the architecture should match the data. Dense layers suit tabular features, convolutions suit images, recurrent layers suit sequences and self-attention relates all words in a sentence at once. Dropout helps small models generalise, and scaling or normalising inputs makes training stable. In the OpenCV step, Otsu's method showed how a threshold can be chosen automatically, and also that simple thresholding struggles on busy backgrounds.

## Results
The ANN reached 95.61% test accuracy, with 97.62% recall on malignant tumours. Malignant recall matters most here, because missing a cancer is the more dangerous mistake.

The OpenCV step produced the 5×5 preprocessing grid, a colour histogram and flipped and rotated copies of one image.

The CNN reached 88.35% test accuracy. The pair it confused most was T-shirt/top and Shirt, which look similar at 28×28 pixels.

The LSTM reached 78.84% test accuracy, while a SimpleRNN with the same settings reached 80.04%, so the SimpleRNN did better in this run. Reviews were limited to 100 words, which saves time but removes text from longer reviews.

For Transformers, the Transformer step has not been run yet, so there is no result to report.

## How the work was checked
Each model was judged on a test set that it did not train on. Accuracy alone can hide problems, so the ANN, CNN and LSTM results were also read with precision, recall, F1 or a confusion matrix, and the training and validation curves were compared to look for overfitting. Saved models are included as .h5 files, and the OpenCV images are kept in the outputs folder as evidence. Random seeds were fixed, although small differences between machines are still possible.

## Next steps
With more time and compute I would tune the models with early stopping, add image augmentation and batch normalisation to the CNN, try longer review lengths and a bidirectional LSTM, and fine-tune a multilingual Transformer on Indian product reviews so that Hinglish text is handled better.
