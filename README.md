# SMS Spam Detection — Classical ML (TF-IDF) vs. Custom Transformer Encoder

> **Natural Language Processing, Imbalanced Text Classification, and Self-Attention Neural Networks**  
> *Università degli Studi di Genova (UniGe) — Machine Learning & Deep Learning*

<p align="center">
  <img src="report/figures/model_comparison.png" alt="SMS Spam Detection Model Comparison" width="98%"/>
</p>

## Overview

Filtering unsolicited commercial and fraudulent SMS messages (*spam* / *smishing*) requires balancing **minority-class recall** against **near-zero false positives** on genuine personal messages (*ham*)—all within short, informal, abbreviation-heavy texts.

Using the **UCI SMS Spam Collection** corpus (**5,169 unique SMS messages** after deduplication: **87.4% Ham** vs. **12.6% Spam**), this project designs, tunes, and benchmarks two end-to-end NLP pipelines:

1. **Deep Learning — Custom Transformer Encoder (`src/transformer_model.py`):**
   * Frequency-ranked integer tokenization + sequence padding/truncation (`maxlen = 50`, chosen from corpus word-length distribution analysis).
   * Custom TensorFlow/Keras **`InputAndPositionalEmbedding` (`IEPE`)** + **`TransformerEncoderBlock` (`TL`)** (Multi-Head Self-Attention, residual `LayerNormalization`, position-wise ReLU Feed-Forward network, `GlobalAveragePooling1D`, and `Softmax` head).
   * Achieves **99.1% test accuracy**, **100% spam precision (0 false positives out of 672 genuine messages)**, and a **0.97 spam $F_1$-score**.
2. **Classical Machine Learning — Normalized TF-IDF + `GridSearchCV` (`src/classical_models.py`):**
   * Linguistic normalization (`transform_text`: punctuation filtering, English stopword removal, **WordNet lemmatization**, and **Porter stemming**) $\to$ 3,000-feature **TF-IDF** vectorization.
   * 3-fold `GridSearchCV` optimizing minority-class **$F_1$-score** across **Random Forest**, **RBF-Kernel Support Vector Classifier (`SVC`)**, and **$k$-Nearest Neighbors** (comparing Euclidean vs. Cosine distance in high-dimensional sparse TF-IDF space).

📄 **[Read the Full Technical Report (PDF)](report/SMS_Spam_Detection_Report.pdf)** | 📊 **[View Defense Presentation Slides (PDF)](presentation/Soutenance_ML_SPAM.pdf)** | 📓 **[Explore Jupyter Notebook](notebooks/SMS_Spam_Detection.ipynb)**

---

## Key Results (Held-Out External Test Set, $n = 776$)

| Model | Text Representation | Accuracy | Ham $F_1$ | Spam Precision | Spam Recall | **Spam $F_1$** | False Positives |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Transformer Encoder (DL)** | Token IDs + Positional Emb. ($L=50, d=32$) | **99.1%** | **0.995** | **1.000** | **0.933** | **0.965** | **0 / 672** |
| **SVC (RBF Kernel)** | Stemmed & Lemmatized TF-IDF (3,000 feat.) | 96.3% | 0.979 | 0.912 | 0.798 | **0.851** | 8 / 672 |
| **Random Forest** (300 trees) | Stemmed & Lemmatized TF-IDF (3,000 feat.) | 95.9% | 0.977 | 0.986 | 0.702 | **0.820** | 1 / 672 |
| **$k$-NN (Cosine, $k=1$)** | Stemmed & Lemmatized TF-IDF (3,000 feat.) | 94.2% | 0.967 | 0.892 | 0.641 | **0.746** | 8 / 672 |
| **$k$-NN (Euclidean)** | Stemmed & Lemmatized TF-IDF (3,000 feat.) | 90.7% | 0.947 | 0.705 | 0.529 | **0.604** | 23 / 672 |

*(Note: In the refactored [`src/`](src/) CLI pipeline—where `transform_text` stemming is applied consistently to both training and test splits with stratified sampling—classical RBF-SVC and Random Forest reach **98.1%** and **97.9%** accuracy [`0.921` and `0.914` spam $F_1$], while the custom Transformer Encoder remains the top overall performer at **99.1%** accuracy and **0.965** spam $F_1$.)*

---

## Exploratory Data Analysis & Architecture Highlights

<p align="center">
  <img src="report/figures/word_distribution.png" alt="Distribution of Number of Words by Target (Ham vs Spam)" width="54%"/>
  &nbsp;&nbsp;
  <img src="report/figures/cm_transformer.png" alt="Transformer Encoder Confusion Matrix" width="38%"/>
</p>

* **Structural Length Signal:** Deduplicating the raw 5,572-message UCI dataset removes 403 duplicate templates, leaving **4,516 Ham (87.4%)** and **653 Spam (12.6%)** messages. Spam texts are nearly **twice as long** on average as legitimate messages (**137.7 ± 29.8** vs. **70.9 ± 56.7** characters; **27.8 ± 7.0** vs. **17.3 ± 13.6** words), clustering tightly near the 160-character single-SMS billing limit. Because >97% of messages (and 100% of spam messages, max 46 words) fall below 50 words, `maxlen = 50` captures complete SMS context without excess padding.
* **Why Self-Attention Outperforms Bag-of-Words TF-IDF:** The custom Transformer Encoder (`embed_dim = 32`, `num_heads = 2`, `ff_dim = 32`, `dropout = 0.1`) preserves word order, numeric prize/phone patterns, and call-to-action phrasing (*"claim your free prize text..."*), cutting total test errors by **76%** compared to the best classical baseline (`7` errors vs. `29` for RBF-SVC).
* **Cosine vs. Euclidean Geometry in TF-IDF Space:** Switching $k$-NN from Euclidean distance to **Cosine similarity** increases spam $F_1$ from `0.60` to `0.75` and cuts false positives nearly threefold (`23` $\to$ `8`), demonstrating the importance of angular metrics in sparse high-dimensional text vectors.

---

## Repository Structure

```text
unige-ml-spam-detection/
├── run_pipeline.py                            # End-to-end CLI runner (EDA + Classical GridSearchCV + Transformer)
├── requirements.txt                           # Python dependencies (numpy, pandas, scikit-learn, nltk, tensorflow)
├── src/
│   ├── data_preprocessing.py                  # Deduplication, corpus length stats, NLTK normalization & TF-IDF
│   ├── classical_models.py                    # 3-fold F1 GridSearchCV for Random Forest, RBF-SVC & k-NN
│   └── transformer_model.py                   # Custom Keras Transformer Encoder (`IEPE` + `TL` self-attention)
├── data/
│   ├── SMSSpamCollection.txt                  # Raw UCI SMS Spam Collection dataset (5,572 TSV records)
│   └── stats/                                 # Exported summary statistics (all, ham, spam)
├── notebooks/
│   └── SMS_Spam_Detection.ipynb               # Full interactive Jupyter / Colab notebook
├── report/
│   ├── SMS_Spam_Detection_Report.pdf          # Written technical report (compiled PDF)
│   ├── main.tex                               # LaTeX source of the technical report
│   └── figures/                               # Confusion matrices, word-count histogram & model comparison plots
└── presentation/
    ├── Soutenance_ML_SPAM.pdf                 # Defense presentation slides (PDF)
    └── Soutenance_ML_SPAM.pptx                # Defense presentation slides (PowerPoint)
```

---

## Quickstart

### 1. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Evaluation Pipeline
```bash
# Run EDA + TF-IDF Classical ML GridSearchCV + generate comparison chart
python3 run_pipeline.py --fast-svc

# Run full 9x9 logarithmic SVC grid + train the Keras Transformer Encoder from scratch
python3 run_pipeline.py --train-transformer
```

---

## Academic Context & Author

* **Author:** **Valentin Lieppe**
* **Institution:** Università degli Studi di Genova (UniGe) — *Machine Learning & Deep Learning*
* **Dataset Reference:** T. A. Almeida, J. M. G. Hidalgo, and A. Yamakami, *"Contributions to the Study of SMS Spam Filtering: New Collection and Results,"* ACM DocEng, 2011 ([UCI ML Repository #228](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)).
