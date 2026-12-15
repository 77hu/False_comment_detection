<h1 align="center">🔍 False_comment_detection — Fake Review Classifier (Random Forest)</h1>

<p align="center">
  <b>A machine-learning pipeline that classifies e-commerce reviews as fake or real using a Random Forest over a multi-stage NLTK text-preprocessing pipeline</b><br>
  <em>scikit-learn Random Forest · NLTK lemmatization · bigram features · TF-IDF · pre-trained model + labeled dataset</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-Random_Forest-F7931E?logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/NLTK-3.8+-154F5B?logoColor=white" alt="NLTK">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
</p>

<p align="center">
  <b>English</b> | <a href="README_zh.md">中文文档</a>
</p>

---

## What is False_comment_detection?

**False_comment_detection** is a **fake-review (opinion-spam) binary classifier** built on a **scikit-learn Random Forest**. It fuses numeric features (star rating), categorical features (verified-purchase flag, product category), and text features (product title + review title + review body) into one model that outputs a `fake`/`real` label with confidence probabilities. The text goes through a **five-stage NLTK preprocessing pipeline** — tokenize → clean (punctuation / short tokens / stopwords) → lemmatize → bigram generation — before TF-IDF vectorization, which measurably improves feature quality over a raw count vectorizer. The repository ships the training/inference **Jupyter notebook**, a **pre-trained model** (`fake_review_rf_model.pkl`), a **labeled dataset** (`clear_data.csv`), and an interactive HTML visualization page.

## ✨ Key Features

- 🌲 **Random Forest ensemble** — multi-tree voting for robust fake/real classification with `predict_proba` confidence, lowering overfitting versus a single decision tree.
- 📝 **Five-stage NLP pipeline** — `word_tokenize` → punctuation/short-token/stopword cleaning → `WordNetLemmatizer` (running→run, better→good) → `nltk.bigrams` phrase features, with empty/over-cleaned-input guards (`__empty__` sentinel).
- 🧮 **Mixed feature types** — numeric (`RATING`), categorical (`VERIFIED_PURCHASE`, `PRODUCT_CATEGORY`), and text (`PRODUCT_TITLE`, `REVIEW_TITLE`, `REVIEW_TEXT`) combined via `combine_text_columns`.
- 📓 **Reproducible notebook** — `fake_model.ipynb` contains the full training + inference walkthrough.
- 💾 **Pre-trained artifact** — `fake_review_rf_model.pkl` (~1.7 MB) ready to load with `joblib`; `clear_data.csv` is the labeled fake/real dataset.

## 🚀 Quick Start

```bash
git clone https://github.com/77hu/False_comment_detection.git
cd False_comment_detection

pip install pandas scikit-learn nltk joblib

python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"

jupyter notebook fake_model.ipynb     # training + inference walkthrough
```

Load the pre-trained model and predict:

```python
import joblib, pandas as pd
model = joblib.load("fake_review_rf_model.pkl")

new_review = pd.DataFrame({
    'RATING': [4],
    'VERIFIED_PURCHASE': ['Y'],
    'PRODUCT_CATEGORY': ['Shoes'],
    'PRODUCT_TITLE': ['Wireless Headphones Bluetooth 5.0'],
    'REVIEW_TITLE': ['Great sound, short battery life'],
    'REVIEW_TEXT': ['I bought these last week ...'],
})
print(model.predict(new_review))            # ['real'] or ['fake']
print(model.predict_proba(new_review))      # confidence per class
```

## 📁 Project Structure

```
False_comment_detection/
├── fake_model.ipynb             # training + inference demo (Jupyter)
├── fake_review_rf_model.pkl     # pre-trained Random Forest (~1.7 MB)
├── clear_data.csv               # labeled dataset (fake/real)
├── fake_review_dynamic.html     # interactive visualization page
└── README.md
```

## 🛠️ Tech Stack

`Python 3.10+` · `scikit-learn` (RandomForestClassifier, TF-IDF) · `NLTK` (tokenize, lemmatize, bigrams, stopwords) · `pandas` · `joblib` · `Jupyter` — fake review detection, opinion spam, text classification, NLP feature engineering, ensemble learning.

## ❓ FAQ

### What features does the fake-review model use?

Six: the numeric star `RATING`, the categorical `VERIFIED_PURCHASE` and `PRODUCT_CATEGORY`, and three text fields (`PRODUCT_TITLE`, `REVIEW_TITLE`, `REVIEW_TEXT`). The text fields are concatenated, run through the NLTK lemmatization + bigram pipeline, then TF-IDF vectorized before training the Random Forest.

### Why add bigrams on top of lemmatized unigrams?

Single lemmatized tokens lose phrase meaning. Adding bigrams (e.g. "good product", "not as described") captures common opinion phrases that distinguish genuine from deceptive reviews, improving feature quality over a plain bag-of-words count vectorizer.

### How is the model evaluated?

With standard classification metrics on the held-out data: accuracy, precision, recall, and F1 for the `fake` class, plus `predict_proba` confidence so a business can pick its own decision threshold rather than the default 0.5.

## 📄 License

For learning and research purposes. © [77hu](https://github.com/77hu)

---

<p align="center">
  Found this useful? A ⭐ star helps others discover it.<br>
  <sub><a href="README_zh.md">中文文档：预处理管线、特征工程与模型评估细节</a></sub>
</p>
