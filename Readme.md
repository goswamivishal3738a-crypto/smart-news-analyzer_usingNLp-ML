# 🧠 NLP Smart News Analyzer Project

## 📌 Project Title

**Smart News Analyzer: Multi-Task NLP System for Classification, Sentiment & Topic Modeling**

---

## 📖 Introduction

This project is an NLP-based application that analyzes input text and provides multiple insights using Machine Learning and Natural Language Processing techniques.

The system can:

* Classify text into categories
* Identify hidden topics
* Perform Part-of-Speech (POS) tagging
* Extract Named Entities (NER)

All functionalities are integrated into a simple and interactive web interface using **Streamlit**.

---

## 🎯 Objectives

* To classify text using Machine Learning models
* To identify topics using LDA (Latent Dirichlet Allocation)
* To perform POS tagging
* To extract named entities (NER)
* To build a user-friendly UI for real-time text analysis

---

## 🛠 Technologies Used

* Python
* Pandas, NumPy
* Scikit-learn
* NLTK
* SpaCy
* Gensim
* Streamlit

---

## Features

###  1. Text Classification

* Model Used: Logistic Regression
* Predicts category:

  * SPORTS
  * POLITICS
  * TECH
  * BUSINESS

---

### 2. Topic Modeling

* Model Used: LDA (Latent Dirichlet Allocation)
* Identifies hidden topics in text
* Topics are interpreted manually

---

### 3. POS Tagging

* Implemented using NLTK
* Provides grammatical structure of sentence

---

###  4. Named Entity Recognition (NER)

* Implemented using SpaCy
* Extracts:

  * Person
  * Location
  * Organization
  * Date

---

## 🖥️ UI Preview

### Smart News Analyzer Interface

<p align="center">
  <img src="ui_.png" width="700"/>
</p>

## 🔄 Workflow

1. Data Collection (News dataset from Kaggle)
2. Text Preprocessing (cleaning, stopwords removal, lemmatization)
3. Feature Extraction using TF-IDF
4. Model Training (Naive Bayes & Logistic Regression)
5. Topic Modeling using LDA
6. POS Tagging & NER
7. UI Development using Streamlit

---

## 📊 Models Used

| Model               | Purpose                    |
| ------------------- | -------------------------- |
| Naive Bayes         | Baseline model             |
| Logistic Regression | Final classification model |
| LDA                 | Topic modeling             |

---

## 🚀 How to Run the Project

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Download SpaCy model

```bash
python -m spacy download en_core_web_sm
```

### Step 3: Run the application

```bash
streamlit run app.py
```

---

## 🧪 Sample Inputs

Try these examples:

* The football team won the match
* The government passed a new law
* Apple launched a new iPhone
* The company reported high profits


---

## 🔮 Future Scope

* Use advanced models like BERT or LSTM
* Improve UI with charts and visualizations
* Add multilingual support
* Deploy as a web application

---

## 👨‍💻 Author

**Vishal Goswami**

---

## 📌 Note

Logistic Regression provides accurate classification, while LDA gives approximate topic insights based on word distribution.
