# Sentiment Analysis with RNN, LSTM and GRU (Deep Learning PR 5)

Binary sentiment classification (positive / negative) of 50,000 IMDB movie reviews in TensorFlow/Keras, comparing an ANN baseline, SimpleRNN, LSTM, stacked LSTM and GRU.

**Author:** Herit · **GRID:** `YOUR_GRID` · Red & White Skill Education
**Files:** [`DL_PR5.ipynb`](DL_PR5.ipynb) · [`DL_PR5.html`](DL_PR5.html) · [`plots/`](plots)

## Dataset
[IMDB Dataset of 50K Movie Reviews (Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews). Download `IMDB Dataset.csv` and place it next to the notebook (it is not stored in this repository).

**Citation:** Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis.* Proceedings of ACL-HLT 2011.

## Preprocessing
1. Removed 418 duplicate reviews (50,000 → 49,582) **before** splitting, to avoid leakage.
2. Lowercased, removed HTML tags, kept only letters and apostrophes. Stop-words are kept because *not* and *never* carry sentiment.
3. Stratified 80/20 split (39,665 train / 9,917 test).
4. `Tokenizer(num_words=10000, oov_token='<OOV>')` fitted on training text only.
5. Pre-padding and pre-truncation to `MAXLEN = 200`.

> Review length: median 172, mean 230, 90th percentile 449, 95th 587 words. `MAXLEN = 200` is **below** the 90th–95th percentile rule, chosen to keep single-core CPU training practical.

![Length distribution](plots/length_distribution.png)
*Review lengths are right-skewed and similar for both classes.*

## The three recurrent cells

**RNN.** A SimpleRNN reads one word at a time and updates one hidden state, `h(t) = tanh(Wxh·x(t) + Whh·h(t−1) + b)`, reusing the same weights at every step. It is small (6,208 recurrent parameters for 64 units), but the whole state is overwritten at each step and gradients pass through a long product of Jacobians. Here its training was unstable and it scored below the ANN.

![Manual forward pass](plots/rnn_forward_heatmap.png)
*Hidden states of a hand-written NumPy RNN cell, matching Keras `SimpleRNN` exactly.*

**LSTM.** Adds a cell state updated by gated addition, controlled by forget, input and output gates. This gives information and gradients a smoother path through time. It has 4× the recurrent parameters of a SimpleRNN (24,832).

**GRU.** Merges cell and hidden state and uses two gates (update and reset). It has 24% fewer recurrent parameters than the LSTM (18,816) with practically the same accuracy.

## Gradient flow
![Gradient norms](plots/gradient_norms_all_cells.png)
*Gradient norm of the loss with respect to h(t), 64 reviews, log scale. The SimpleRNN curve is erratic and falls about 15–20× going back from the last step; GRU and LSTM decay gradually. The expected orders-of-magnitude collapse did not appear, and in absolute size the SimpleRNN gradient is larger, so this run does not show "bigger gradients" for the gated cells. The trained layers are unrolled cell by cell, because the loss only reads the last output and the gradient of the Keras output tensor would be zero elsewhere.*

## Results

| Model | Parameters | Time per Epoch (s) | Epochs Trained | Test Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| ANN baseline | 729,729 | 8.7 | 5 | 0.8530 | 0.8552 | 0.8511 | 0.8532 | 0.9299 |
| SimpleRNN | 326,273 | 30.7 | 4 | 0.8217 | 0.8362 | 0.8019 | 0.8187 | 0.8911 |
| LSTM | 344,897 | 68.7 | 6 | 0.8791 | **0.8790** | 0.8802 | 0.8796 | 0.9462 |
| Stacked LSTM | 357,281 | 88.5 | 7 | 0.8744 | 0.8532 | **0.9054** | 0.8785 | 0.9446 |
| GRU | 338,881 | 78.0 | 6 | **0.8798** | 0.8700 | 0.8941 | **0.8819** | **0.9470** |

*Times were measured on one CPU core and are noisy.*

![Training curves](plots/training_curves_rnn_lstm_gru.png)
*LSTM and GRU train smoothly and overfit after epoch 3; the SimpleRNN is erratic.*

![ROC curves](plots/roc_curves.png)
*LSTM and GRU overlap; the SimpleRNN is lowest.*

![Accuracy by sequence length](plots/accuracy_vs_sequence_length.png)
*SimpleRNN accuracy shows no clear trend with sequence length.*

![Clipping](plots/exploding_gradients_clipping.png)
*SGD lr=1.0: clipping cuts the maximum batch loss from 7.86 to 1.51, but accuracy stays near 50% because the learning rate is still too large.*

![Accuracy by review length](plots/accuracy_by_length.png)
*Both SimpleRNN and GRU lose accuracy on reviews over 250 words.*

![Hidden units](plots/hidden_unit_sensitivity.png)
*32 units scored best for both LSTM and GRU (6 epochs, one seed).*

## Limitations seen in testing
On hand-written sentences the best model (GRU) failed on negation ("The movie was not good at all" → positive), double negation, sarcasm and a mixed review with a negative ending, and gave "Fine." a confident positive.

## Recommendation
**Use a GRU.** It has the best accuracy (87.98%), F1 and ROC-AUC with fewer weights than the LSTM. The margin over the LSTM (0.07 points) is within random-seed noise, so an LSTM is also defensible; on this CPU the GRU was not faster. Limitations: embeddings are learned from scratch (no pretrained knowledge) and reviews are read in one direction only.

## Video
`PASTE_VIDEO_LINK_HERE`

## Tools used
Python · TensorFlow / Keras · scikit-learn · pandas · NumPy · Matplotlib · seaborn · Jupyter Notebook

## How to run
```bash
pip install -r requirements.txt
jupyter notebook DL_PR5.ipynb     # Restart & Run All
```
On Kaggle: import the notebook, attach the dataset above and choose a GPU accelerator. Results will differ slightly from the table.
