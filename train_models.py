import pandas as pd
import numpy as np
import re
import string
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("Loading dataset...")
df = pd.read_csv("data/emails.csv")
print("Dataset shape:", df.shape)

# Setup NLTK preprocessing
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    STOPWORDS = set(stopwords.words("english"))
    STOPWORDS.discard("won")
    lemmatizer = WordNetLemmatizer()
    USE_NLTK = True
except Exception:
    FALLBACK_STOPWORDS = set('''
    a about above after again against all am an and any are aren't as at be
    because been before being below between both but by can't cannot could
    couldn't did didn't do does doesn't doing don't down during each few for
    from further had hadn't has hasn't have haven't having he he'd he'll he's
    her here here's hers herself him himself his how how's i i'd i'll i'm i've
    if in into is isn't it it's its itself let's me more most mustn't my myself
    no nor not of off on once only or other ought our ours ourselves out over
    own same shan't she she'd she'll she's should shouldn't so some such than
    that that's the their theirs them themselves then there there's these they
    they'd they'll they're they've this those through to too under until up
    very was wasn't we we'd we'll we're we've were weren't what what's when
    when's where where's which while who who's whom why why's with won't would
    wouldn't you you'd you'll you're you've your yours yourself yourselves
    '''.split())
    STOPWORDS = FALLBACK_STOPWORDS
    STOPWORDS.discard("won")
    lemmatizer = None
    USE_NLTK = False

def clean_text(text):
    text = str(text).lower()
    text = re.sub(f"[{string.punctuation}]", " ", text)
    text = re.sub(r"\d+", " ", text)
    tokens = text.split()
    if USE_NLTK:
        tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in STOPWORDS]
    else:
        tokens = [word for word in tokens if word not in STOPWORDS]
    return " ".join(tokens)

print("Preprocessing text...")
df["clean_text"] = df["text"].apply(clean_text)

print("Splitting train/test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["label"],
    test_size=0.2, random_state=42, stratify=df["label"]
)

print("Vectorizing text using TF-IDF...")
vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Training Naive Bayes...")
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)

print("Training Linear SVM...")
svm_model = LinearSVC()
svm_model.fit(X_train_tfidf, y_train)

print("Saving models...")
joblib.dump(nb_model, "nb_model.pkl")
joblib.dump(svm_model, "svm_model.pkl")
joblib.dump(svm_model, "spam_classifier_model.pkl")  # default best model
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("All models trained and saved successfully!")
