import streamlit as st
import pandas as pd
import re
import nltk
import spacy

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk import pos_tag

# ML
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# LDA
from gensim import corpora
from gensim.models import LdaModel

# -------------------- DOWNLOADS --------------------
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

@st.cache_resource
def load_spacy():
    return spacy.load("en_core_web_sm")

nlp = load_spacy()

# -------------------- PREPROCESS --------------------
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

# -------------------- LOAD DATA --------------------
@st.cache_data
def load_data():
    df = pd.read_json("data/News_Category_Dataset_v3.json", lines=True)

    df = df[df['category'].isin(['POLITICS', 'SPORTS', 'TECH', 'BUSINESS'])]

    df['text'] = df['headline'] + " " + df['short_description']
    df = df[['text', 'category']]

    # balance dataset
    min_samples = df['category'].value_counts().min()
    df = df.groupby('category').apply(lambda x: x.sample(min_samples)).reset_index(drop=True)

    return df

df = load_data()

# -------------------- LOAD MODELS --------------------
@st.cache_resource
def load_models(df):

    df['clean_text'] = df['text'].apply(preprocess)

    X = df['clean_text']
    y = df['category']

    X_train, X_test, y_train, y_test = train_test_split(X, y)

    # TF-IDF + Logistic Regression
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)

    model = LogisticRegression(max_iter=200)
    model.fit(X_train_tfidf, y_train)

    # LDA
    tokenized = [word_tokenize(text) for text in df['clean_text']]
    dictionary = corpora.Dictionary(tokenized)
    corpus = [dictionary.doc2bow(text) for text in tokenized]

    lda_model = LdaModel(corpus=corpus, id2word=dictionary, num_topics=4, passes=5)

    return model, vectorizer, lda_model, dictionary

lr_model, vectorizer, lda_model, dictionary = load_models(df)

# -------------------- TOPIC NAMES --------------------
topic_names = {
    0: "POLITICS",
    1: "SPORTS",
    2: "TECH",
    3: "BUSINESS"
}

# -------------------- UI --------------------
st.title("🧠 NLP Text Analyzer")

text = st.text_input("Enter a sentence:")

if text:
    clean = preprocess(text)
    vec = vectorizer.transform([clean])

    # Classification
    pred = lr_model.predict(vec)[0]
    st.subheader("📌 Predicted Category:")
    st.write(pred)

    # LDA Topic
    bow = dictionary.doc2bow(word_tokenize(clean))
    topics = lda_model.get_document_topics(bow)
    top_topic = max(topics, key=lambda x: x[1])[0]

    st.subheader("📊 Topic (LDA):")
    st.write(topic_names[top_topic])

    # POS Tagging (FIXED DISPLAY)
    pos = pos_tag(word_tokenize(text))
    st.subheader("📝 POS Tags:")
    st.text(str(pos))

    # NER
    doc = nlp(text)

    st.subheader("🏷 Named Entities:")

    if doc.ents:
        for ent in doc.ents:
            st.write(f"{ent.text} → {ent.label_}")
    else:
        st.write("No named entities found.")