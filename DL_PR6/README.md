# DL PR 6: Opening the Transformer
**Attention, Encoder, Decoder and Inference with Pretrained Models**

Red & White Skill Education · Deep Learning · Practical Report 6

This project opens up small pretrained Transformers, inspects their attention weights, rebuilds the key equations in NumPy and checks them against a real model. No model is trained or fine-tuned.

## Models used
| Hugging Face model ID | Family | Used for |
|---|---|---|
| `distilbert-base-uncased-finetuned-sst-2-english` | Encoder-only | Sentiment, attention heads, positions, LayerNorm, evaluation |
| `distilbert-base-uncased` | Encoder-only | Fill-mask |
| `gpt2` | Decoder-only | Causal attention, generation, KV-cache |
| `t5-small` | Encoder-decoder | Cross-attention, translation, summarisation |

**Data:** 200 reviews from the IMDB test split (shuffled with seed 42).

## Concepts

### Self-attention
Each token is turned into a Query, a Key and a Value. The token's new representation is a weighted average of all Values, with weights `softmax(QKᵀ / √d_k)`. Dividing by √d_k stops large dot products from saturating the softmax. All tokens are processed in parallel.

### Multi-head attention
The model dimension is split into several smaller heads (768 = 12 × 64 in DistilBERT). Each head learns its own projections and can focus on a different relationship. The head outputs are concatenated and mixed by an output projection.

### Positional encoding
Self-attention on its own ignores word order, so position information is added to the embeddings. The original Transformer uses fixed sines and cosines, DistilBERT learns its position vectors, and T5 uses relative position biases.

### Layer normalization
LayerNorm rescales each token vector across its own features, then applies a learned scale (gamma) and shift (beta). It does not depend on batch size or padding, unlike BatchNorm.

### Masked self-attention
Scores for future tokens are set to −∞ before the softmax, so their weights are exactly zero. This stops a decoder from looking at the words it is meant to predict.

### Cross-attention
Queries come from the decoder, while Keys and Values come from the encoder output. This lets the decoder look at the source sentence while writing each output word.

### Inference
A decoder generates one token at a time and feeds it back as input. The KV-cache stores the Keys and Values of earlier tokens so they are not recomputed at every step.

## Plots
![Self-attention weights](plots/attention_scratch.png)
*Figure 1: Self-attention computed in NumPy on a random 4-token input. Each row sums to 1.*

![Positional encoding](plots/positional_encoding.png)
*Figure 2: Sinusoidal positional encoding for 50 positions and 128 dimensions.*

![Causal mask](plots/causal_mask.png)
*Figure 3: Causal attention. All weights above the diagonal are zero.*

![Cross-attention](plots/cross_attention.png)
*Figure 4: T5 cross-attention, output tokens against input tokens (created by the full run).*

## Evaluation results
<!--eval-->
*Pending: run the notebook to fill in accuracy, precision, recall, F1 and the truncation study.*
<!--/eval-->

## Measured disadvantages
<!--limits-->
*Pending: run the notebook to fill in the context-window and sequence-length measurements.*
<!--/limits-->

## How to run
```bash
pip install -r requirements.txt
python make_submission.py
```
This executes `DL_PR6.ipynb`, saves the plots, exports `DL_PR6.html` and creates the submission ZIP.

## Video
Video link: *add your Google Drive or unlisted YouTube link here*
