import streamlit as st
import pandas as pd
import string

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# -----------------------------
# LARGE EMOTION DATASET
# -----------------------------

data = {
    "text": [

        # HAPPY
        "I am happy",
        "I feel happy",
        "I am very happy today",
        "Life is beautiful",
        "I feel amazing",
        "I love you",
        "I love my life",
        "I feel joyful",
        "I feel blessed",
        "I feel great",
        "Today is wonderful",
        "I feel positive",
        "I am proud",
        "I feel relaxed",
        "I feel excited",
        "I am smiling",
        "I feel awesome",
        "I feel fantastic",
        "I feel delighted",
        "I feel cheerful",

        # SAD
        "I am sad",
        "I feel depressed",
        "I feel lonely",
        "I feel hopeless",
        "Nothing makes me happy",
        "I feel miserable",
        "I am crying",
        "I feel empty",
        "I am heartbroken",
        "I feel lost",
        "I feel down",
        "I am tired of everything",
        "I feel hurt",
        "I feel abandoned",
        "I feel disappointed",
        "I feel low",
        "I feel broken",
        "I feel upset",
        "I feel unhappy",
        "I feel sorrow",

        # ANGRY
        "I am angry",
        "I feel furious",
        "I am frustrated",
        "I feel irritated",
        "I am mad",
        "This makes me angry",
        "I feel rage",
        "I am annoyed",
        "I hate everything",
        "I feel aggressive",
        "I will slap you",
        "I want to hit someone",
        "I feel violent",
        "I feel offended",
        "I feel insulted",
        "I feel betrayed",
        "I feel mad at you",
        "You make me angry",
        "I feel hostile",
        "I feel resentful",

        # ANXIOUS
        "I feel anxious",
        "I feel stressed",
        "I am nervous",
        "I feel worried",
        "I cannot relax",
        "I feel tense",
        "I am overthinking",
        "I feel panic",
        "I feel pressure",
        "I am scared",
        "I feel uneasy",
        "I am afraid",
        "I feel restless",
        "I feel insecure",
        "I feel overwhelmed",
        "I feel tense about exam",
        "I am worried about future",
        "I feel nervous about interview",
        "I feel anxious about results",
        "I feel panic inside"
    ],
    "label": (
        ["Happy"] * 20 +
        ["Sad"] * 20 +
        ["Angry"] * 20 +
        ["Anxious"] * 20
    )
}

df = pd.DataFrame(data)

# -----------------------------
# SIMPLE PREPROCESSING
# -----------------------------

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

df["clean_text"] = df["text"].apply(preprocess)

# -----------------------------
# TF-IDF + LOGISTIC REGRESSION
# -----------------------------

vectorizer = TfidfVectorizer(ngram_range=(1,2))
X = vectorizer.fit_transform(df["clean_text"])
y = df["label"]

model = LogisticRegression(max_iter=3000)
model.fit(X, y)

accuracy = model.score(X, y)

# -----------------------------
# STREAMLIT UI
# -----------------------------

st.set_page_config(page_title="Mental Health Emotion Detection App")

st.title("🧠 Mental Health Emotion Detection App")
st.write("Detects emotions: Happy, Sad, Angry, Anxious")
st.write(f"### 📊 Model Accuracy: {round(accuracy*100,2)}%")

st.markdown("---")

user_input = st.text_area("✍️ Enter your text here:")

if st.button("🔍 Analyze Emotion"):

    if user_input.strip() != "":

        cleaned = preprocess(user_input)
        vectorized = vectorizer.transform([cleaned])

        prediction = model.predict(vectorized)[0]
        probabilities = model.predict_proba(vectorized)[0]
        confidence = max(probabilities)

        if prediction == "Happy":
            st.success(f"😊 Emotion Detected: {prediction}")

        elif prediction == "Sad":
            st.error(f"😢 Emotion Detected: {prediction}")

        elif prediction == "Angry":
            st.warning(f"😡 Emotion Detected: {prediction}")

        else:
            st.info(f"😰 Emotion Detected: {prediction}")

        st.write(f"### 📈 Confidence Score: {round(confidence*100,2)}%")

    else:
        st.warning("⚠️ Please enter some text.")