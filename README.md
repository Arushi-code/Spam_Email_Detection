# Spam Email Detection using Machine Learning

**Task 1 — OutriX AI Internship**
Build a Python-based model to classify emails as spam or ham using natural language processing and machine learning techniques.

## Overview

This project builds a complete, end-to-end spam classifier:

1. **Preprocess** raw email/message text (lowercasing, URL/number normalization, punctuation removal, stopword removal, lemmatization)
2. **Extract features** using **TF-IDF** (unigrams + bigrams)
3. **Train** two classifiers — **Multinomial Naive Bayes** and **Linear SVM**
4. **Evaluate** with accuracy, precision, recall, F1-score, and confusion matrices
5. **Save** the trained model and test it on brand-new custom messages

## Project Structure

```
spam_project/
├── detection.ipynb   # Main notebook — open this one (already run, with outputs/plots visible)
├── generate_dataset.py          # Builds data/emails.csv (labeled spam/ham dataset)
├── data/
│   └── emails.csv               # Labeled dataset (label, text)
├── spam_classifier_model.pkl    # Saved best-performing trained model
├── tfidf_vectorizer.pkl         # Saved fitted TF-IDF vectorizer
└── requirements.txt
```

## About the Dataset

`data/emails.csv` is a synthetically generated dataset of ~420 labeled messages (spam/ham), built from realistic templates (fake prize notifications, phishing alerts, work emails, casual messages, etc.) with randomized names/amounts/links so every row is unique. It's included so the whole project runs offline with no setup.

**To use a real dataset instead** (recommended for your video demo / submission), download a public corpus such as the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) or the [Enron-Spam dataset](https://www2.aueb.gr/users/ion/data/enron-spam/), save it as `data/emails.csv` with the same two columns (`label`, `text`), and the notebook works unchanged.

## Setup

```bash
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet   # optional, for full NLTK preprocessing
jupyter notebook detection.ipynb
```

> Note: the notebook automatically falls back to a built-in stopword list if NLTK's data packages aren't downloaded or there's no internet connection, so it will still run successfully either way.

To regenerate the dataset from scratch:
```bash
python generate_dataset.py
```

## Results

On the held-out test set, both models achieve strong performance (the synthetic dataset is intentionally template-based, so don't be surprised by very high scores — swap in a real-world dataset to see more realistic numbers):

| Model         | Accuracy | Precision | Recall | F1-score |
|---------------|----------|-----------|--------|----------|
| Naive Bayes   | ~1.00    | ~1.00     | ~1.00  | ~1.00    |
| Linear SVM    | ~1.00    | ~1.00     | ~1.00  | ~1.00    |

The notebook also tests the saved model on entirely new, hand-written sample emails (never seen during training) and correctly labels them spam/ham.


## Possible Extensions

- Train on a real-world dataset (SMS Spam Collection / Enron-Spam) for production-grade results
- Add more models for comparison (Logistic Regression, Random Forest, or a fine-tuned transformer like DistilBERT)
- Add `GridSearchCV` for hyperparameter tuning and k-fold cross-validation
- Wrap the saved model in a small Flask/Streamlit app for a live interactive demo

To run it:
1. Make sure you have run the `detection.ipynb` notebook completely so that it generates `spam_classifier_model.pkl` and `tfidf_vectorizer.pkl`.
2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
3. Open the provided local URL in your browser, enter sample spam and ham emails, and record your screen!
