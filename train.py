import pandas as pd
import numpy as np
import re
import string
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# -----------------------------
# TEXT CLEANING FUNCTION
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text

# -----------------------------
# LOAD DATA
# -----------------------------
fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")

fake["label"] = 1
real["label"] = 0

data = pd.concat([fake, real])
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Combine title + text
data["content"] = data["title"] + " " + data["text"]

# Clean text
data["content"] = data["content"].astype(str).apply(clean_text)

X = data["content"]
y = data["label"]

# -----------------------------
# TF-IDF
# -----------------------------
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X = vectorizer.fit_transform(X)

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =============================
# LOGISTIC REGRESSION
# =============================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n===== Logistic Regression =====")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

cm_lr = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm_lr)

disp = ConfusionMatrixDisplay(confusion_matrix=cm_lr)
disp.plot()
plt.title("Logistic Regression Confusion Matrix")
plt.show()

# =============================
# NAIVE BAYES
# =============================
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

nb_pred = nb_model.predict(X_test)

print("\n===== Naive Bayes =====")
print("Accuracy:", accuracy_score(y_test, nb_pred))
print(classification_report(y_test, nb_pred))

cm_nb = confusion_matrix(y_test, nb_pred)
print("Confusion Matrix:\n", cm_nb)

disp = ConfusionMatrixDisplay(confusion_matrix=cm_nb)
disp.plot()
plt.title("Naive Bayes Confusion Matrix")
plt.show()

# -----------------------------
# SAVE MODELS
# -----------------------------
pickle.dump(model, open("model/model.pkl", "wb"))
pickle.dump(nb_model, open("model/nb_model.pkl", "wb"))
pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))

print("\n All models and vectorizer saved successfully!")