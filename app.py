import streamlit as st
import pickle
import re
import string
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# -----------------------------
# LOAD MODELS
# -----------------------------
model = pickle.load(open("model/model.pkl", "rb"))
nb_model = pickle.load(open("model/nb_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

# -----------------------------
# CLEAN TEXT FUNCTION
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
# TOP WORDS FUNCTION
# -----------------------------
def get_top_features(text, model, vectorizer, n=10):
    feature_names = vectorizer.get_feature_names_out()
    vector = vectorizer.transform([text]).toarray()[0]

    coefs = model.coef_[0]
    indices = vector.argsort()[::-1]

    top_words = []
    for idx in indices:
        if vector[idx] > 0:
            word = feature_names[idx]
            weight = coefs[idx]
            top_words.append((word, weight))
        if len(top_words) == n:
            break

    return top_words

# -----------------------------
# WORD CLOUD FUNCTION
# -----------------------------
def generate_wordcloud(text):
    wc = WordCloud(width=800, height=400, background_color='white')
    wc.generate(text)

    fig, ax = plt.subplots()
    ax.imshow(wc)
    ax.axis("off")

    st.pyplot(fig)

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Fake News Detector", layout="centered")

st.title("📰 AI Fake News Detection System")
st.write("Detect whether a news article is **Real or Fake** using Machine Learning ")

# Model selector
model_choice = st.selectbox(
    " Choose Model",
    ["Logistic Regression", "Naive Bayes"]
)

# Input
input_text = st.text_area(" Enter News Content", height=200)

# -----------------------------
# PREDICTION
# -----------------------------
if st.button(" Analyze News"):
    if input_text.strip() == "":
        st.warning(" Please enter some text!")
    else:
        cleaned = clean_text(input_text)
        vectorized = vectorizer.transform([cleaned])

        # Choose model
        if model_choice == "Logistic Regression":
            prediction = model.predict(vectorized)[0]
            probability = model.predict_proba(vectorized)[0]
        else:
            prediction = nb_model.predict(vectorized)[0]
            probability = nb_model.predict_proba(vectorized)[0]

        # Result
        st.subheader(" Result")
        if prediction == 1:
            st.error(f" Fake News (Confidence: {round(probability[1]*100,2)}%)")
        else:
            st.success(f" Real News (Confidence: {round(probability[0]*100,2)}%)")

        # Confidence breakdown
        st.subheader(" Confidence Score")
        st.write({
            "Real": float(probability[0]),
            "Fake": float(probability[1])
        })

        # Explainability (only for Logistic Regression)
        if model_choice == "Logistic Regression":
            st.subheader(" Important Words")
            top_words = get_top_features(cleaned, model, vectorizer)

            for word, weight in top_words:
                if weight > 0:
                    st.write(f"🔴 {word} (Fake indicator)")
                else:
                    st.write(f"🟢 {word} (Real indicator)")

        # Word Cloud
        st.subheader(" Word Cloud")
        generate_wordcloud(input_text)