# Fake News Detection System using Machine Learning

## Overview

This project is a Machine Learning-based Fake News Detection System that classifies news articles as Real or Fake using Natural Language Processing (NLP) techniques.

With the rapid spread of misinformation online, this system provides an automated solution to detect fake news efficiently and accurately.

---

## Features

* Classifies news as Real or Fake
* Provides confidence scores
* Displays important words influencing prediction
* Generates word cloud visualization
* Interactive Streamlit web interface

---

## Technologies Used

* Python
* Scikit-learn
* Pandas, NumPy
* Matplotlib, Seaborn
* Streamlit
* NLP (TF-IDF Vectorization)

---

## Dataset

* Source: Kaggle Fake News Dataset
* Contains:

  * True.csv → Real news articles
  * Fake.csv → Fake news articles
* Total size: 25,000+ articles 

---

## Methodology

### 1. Data Preprocessing

* Convert text to lowercase
* Remove URLs, punctuation, and special characters
* Combine title and text into a single feature

### 2. Feature Extraction

* Used TF-IDF Vectorization
* Converts text into numerical form for model training

### 3. Model Training

Two models were implemented:

* Logistic Regression
* Multinomial Naive Bayes

### 4. Model Evaluation

Metrics used:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

### 5. Deployment

* Built using Streamlit
* Allows real-time prediction of news articles

---

## Results

| Model               | Accuracy |
| ------------------- | -------- |
| Logistic Regression | 98.3%    |
| Naive Bayes         | 93.5%    |

Logistic Regression performed better due to its ability to capture feature relationships. 

---

## Output Screens

* User Interface for input
* Prediction result (Real/Fake)
* Confidence score
* Important words analysis
* Word cloud visualization

---

## Workflow

Dataset → Preprocessing → TF-IDF → Train-Test Split → Model Training → Evaluation → Deployment

---

## Installation

```bash
git clone https://github.com/your-username/fake-news-detection.git
cd fake-news-detection
pip install -r requirements.txt
```

---

## Usage

```bash
streamlit run app.py
```

Then open in browser:

```
http://localhost:8501
```

---

## Project Structure

```
├── data/
│   ├── True.csv
│   ├── Fake.csv
├── models/
│   ├── model.pkl
│   ├── vectorizer.pkl
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

---

## Future Scope

* Use deep learning models (LSTM, BERT)
* Add multilingual support
* Integrate real-time news APIs
* Improve feature engineering
* Deploy as a full web/mobile application 

---

## Author

Vaidehi Natani
CSE Student

---

## License

This project is for educational purposes.
