import streamlit as st
import pandas as pd
import string
import time
import numpy as np
import requests
from bs4 import BeautifulSoup
import re

# ML & DL
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

import matplotlib.pyplot as plt

# --- HELPER FUNCTION FOR URL TEXT EXTRACTION ---
@st.cache_data(show_spinner="Fetching and cleaning article text from link...")
def extract_text_from_url(url):
    try:
        # 1. Fetch the content
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status() # Raise an exception for bad status codes

        # 2. Parse HTML
        soup = BeautifulSoup(response.content, 'html.parser')

        # Attempt to find the main article content (common tags)
        text = ''
        
        # Look for common article content tags
        for tag in soup.find_all(['p', 'h1', 'h2', 'h3', 'li', 'span'], class_=re.compile('(article|content|body|main|text)', re.I)):
            text += tag.get_text(separator=' ', strip=True) + ' '

        # Fallback: Just get all text from the body if the above is too sparse
        if len(text.split()) < 50:
             text = soup.body.get_text(separator=' ', strip=True)

        # Basic cleaning for excessive whitespace
        clean_text = ' '.join(text.split())

        if len(clean_text) < 50: # If the text is still too short
            return None, "Error: Could not extract enough text from the article (less than 50 words)."

        return clean_text, None

    except requests.exceptions.RequestException as e:
        return None, f"Error: Failed to fetch URL. Check if the link is correct or accessible. ({e})"
    except Exception as e:
        return None, f"An unexpected error occurred during parsing: {e}"

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="📰 Fake News Detector", page_icon="🕵️‍♂️", layout="wide", initial_sidebar_state="expanded")

# -------------------- DARK/LIGHT MODE --------------------
theme = st.sidebar.selectbox("🌗 Choose Theme", ["Light Mode", "Dark Mode"])
if theme == "Dark Mode":
    st.markdown("""
    <style>
    .stApp { background-color: #121212; color: #ffffff; }
    .stButton>button { background: linear-gradient(to right, #1e3c72, #2a5298); color: #fff; }
    </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <style>
    .stApp { background: linear-gradient(135deg, #f0f7ff 0%, #e8f0ff 50%, #ffffff 100%); color: #333; }
    .stButton>button { background: linear-gradient(to right, #4facfe, #00f2fe); color: #fff; }
    </style>
    """, unsafe_allow_html=True)

# -------------------- HEADER --------------------
st.markdown("<h1 style='text-align:center; font-size:50px; font-weight:bold; text-shadow: 1px 1px 3px #b0c4de;'>📰 Fake News Detector</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align:center; color:#444;'>Check whether a news article is <span style='color:green;'>REAL</span> or <span style='color:red;'>FAKE</span></h3>", unsafe_allow_html=True)
st.write("---")

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3209/3209265.png", width=180)
    st.title("⚙️ Navigation")
    menu = st.radio("Go to:", ["🏠 Home", "🧠 Detector", "📊 Model Info", "ℹ️ About"])
    st.write("---")
    st.markdown("**👩‍💻 Developed By:** Rekha Rani")
    st.markdown("📧 *Email:* rekha@example.com")
    st.markdown("**👩‍💻 Developed By:** Yashika Dutt")
    st.markdown("📧 *Email:* yashika@example.com")
    st.write("---")
    st.info("💡 Tip: Paste a short news headline or paragraph for best results!")

# -------------------- LOAD DATA --------------------
@st.cache_resource
def load_data():
    df = pd.read_csv("real_fake news.csv")
    df['clean_text'] = df['Text'].apply(lambda x: str(x).lower().translate(str.maketrans('', '', string.punctuation)))
    return df

dataset = load_data()

# -------------------- TRAIN CLASSICAL ML MODELS --------------------
@st.cache_resource
def train_classical_models(df):
    tfidf = TfidfVectorizer(ngram_range=(1,2), max_features=1500, stop_words='english')
    X = tfidf.fit_transform(df['clean_text'])
    y = df['label'].map({'Fake':0, 'Real':1})
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Random Forest
    rf_model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf_model.predict(X_test))
    rf_report = classification_report(y_test, rf_model.predict(X_test))

    # Logistic Regression
    lr_model = LogisticRegression(max_iter=500)
    lr_model.fit(X_train, y_train)
    lr_acc = accuracy_score(y_test, lr_model.predict(X_test))
    lr_report = classification_report(y_test, lr_model.predict(X_test))

    return rf_model, lr_model, tfidf, rf_acc, lr_acc, rf_report, lr_report

rf_model, lr_model, vectorizer, rf_acc, lr_acc, rf_report, lr_report = train_classical_models(dataset)

# -------------------- TRAIN CNN MODEL --------------------
@st.cache_resource
def train_cnn(df, max_words=5000, max_len=200):
    y = df['label'].map({'Fake':0, 'Real':1}).values
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(df['clean_text'])
    X_seq = tokenizer.texts_to_sequences(df['clean_text'])
    X_pad = pad_sequences(X_seq, maxlen=max_len, padding='post', truncating='post')

    X_train, X_test, y_train, y_test = train_test_split(X_pad, y, test_size=0.2, random_state=42)

    model = Sequential([
        Embedding(input_dim=max_words, output_dim=64, input_length=max_len),
        Conv1D(filters=64, kernel_size=5, activation='relu'),
        GlobalMaxPooling1D(),
        Dense(64, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=3, batch_size=32, verbose=0)
    cnn_acc = model.evaluate(X_test, y_test, verbose=0)[1]

    return model, tokenizer, max_len, cnn_acc

cnn_model, cnn_tokenizer, cnn_max_len, cnn_acc = train_cnn(dataset)

# --- PREDICTION LOGIC ---
def predict_news(text, model_choice):
    """Predicts if news text is Real (1) or Fake (0) and returns the prediction and model accuracy."""
    clean_input = text.lower().translate(str.maketrans('', '', string.punctuation))
    
    if model_choice == "Random Forest":
        input_vec = vectorizer.transform([clean_input])
        pred = rf_model.predict(input_vec)[0]
        acc = rf_acc
    elif model_choice == "Logistic Regression":
        input_vec = vectorizer.transform([clean_input])
        pred = lr_model.predict(input_vec)[0]
        acc = lr_acc
    else:  # CNN
        seq = cnn_tokenizer.texts_to_sequences([clean_input])
        pad_seq = pad_sequences(seq, maxlen=cnn_max_len, padding='post', truncating='post')
        pred_prob = cnn_model.predict(pad_seq, verbose=0)[0][0]
        pred = 1 if pred_prob >= 0.5 else 0
        acc = cnn_acc
        
    return pred, acc


# -------------------- MAIN CONTENT - DETECTOR --------------------
if menu == "🏠 Home":
    # (Home section content remains the same)
    col1, col2 = st.columns(2)
    with col1:
        st.image("https://cdn-icons-png.flaticon.com/512/3311/3311573.png", width=400)
    with col2:
        st.markdown("""
        ### 🔍 What is Fake News?
        Fake news is **false or misleading information** spread to deceive people.  
        It spreads rapidly on social media and can influence opinions or decisions.

        ### 💡 How this app helps:
        - Predicts news using **Random Forest, Logistic Regression, or CNN** - Uses **NLP + TF-IDF / Deep Learning** - Interactive and colorful interface
        """)
        with st.expander("📄 View Sample Dataset"):
            st.dataframe(dataset.head())
        with st.expander("📊 Dataset Stats"):
            counts = dataset['label'].value_counts()
            fig, ax = plt.subplots(figsize=(5,3))
            ax.bar(counts.index, counts.values, color=["#2ecc71", "#e74c3c"])
            ax.set_title("Real vs Fake News Count")
            ax.set_ylabel("Number of Articles")
            st.pyplot(fig)

elif menu == "🧠 Detector":
    st.header("🧠 News Article Analyzer")

    # --- INPUT METHOD CHOICE ---
    input_method = st.radio("Choose Input Method:", ["Paste Text", "Paste News Link (URL)"])

    input_data = ""
    extracted_text = ""
    extraction_error = None
    
    if input_method == "Paste Text":
        st.subheader("✍️ Enter your news article below:")
        input_data = st.text_area(" ", placeholder="Type or paste a news article here...", height=150)
        extracted_text = input_data # Text is direct input
        
    elif input_method == "Paste News Link (URL)":
        st.subheader("🔗 Enter the news article URL:")
        input_data = st.text_input(" ", placeholder="e.g., https://example.com/news-article-title")

    model_choice = st.selectbox("Select Model:", ["Random Forest", "Logistic Regression", "CNN"])

    if st.button("🔎 Analyze News"):
        
        if not input_data.strip():
            st.warning("⚠️ Please enter either text or a link first!")
            st.stop()
            
        # 1. Handle URL input: Scrape text
        if input_method == "Paste News Link (URL)":
            extracted_text, extraction_error = extract_text_from_url(input_data)
            
            if extraction_error:
                st.error(extraction_error)
                st.stop()
            
            st.info(f"Successfully extracted {len(extracted_text.split())} words. The model will now analyze this content.")
            with st.expander("👀 View Extracted Text"):
                st.text(extracted_text)

        # 2. Handle Text Input validation (already done above, but check length)
        elif not extracted_text.strip():
             st.warning("⚠️ Please enter some text first!")
             st.stop()
        
        # 3. Prediction animation
        progress_text = st.empty()
        progress_bar = st.progress(0)
        for i in range(101):
            time.sleep(0.01)
            progress_bar.progress(i)
            progress_text.text(f"Analyzing... {i}% 🔍")
            
        # 4. Perform Prediction
        pred, acc = predict_news(extracted_text, model_choice)

        # 5. Display Result
        if pred == 1:
            st.markdown("<h2 style='color:green; text-align:center;'>🟢 This news is REAL! ✅</h2>", unsafe_allow_html=True)
            st.balloons()
        else:
            st.markdown("<h2 style='color:red; text-align:center;'>🔴 This news is FAKE! 🚫</h2>", unsafe_allow_html=True)
            st.snow()

        st.markdown(f"📈 **Model Accuracy:** `{round(acc*100,2)}%` (using **{model_choice}**)")

elif menu == "📊 Model Info":
    st.header("📊 Model Performance Report")
    
    # Display individual reports if needed
    col1, col2, col3 = st.columns(3)
    col1.metric("✅ RF Accuracy", f"{rf_acc*100:.2f}%")
    col2.metric("➡️ LR Accuracy", f"{lr_acc*100:.2f}%")
    col3.metric("🧠 CNN Accuracy", f"{cnn_acc*100:.2f}%")
    st.write("---")
    
    st.markdown("### 📊 Classification Reports")
    with st.expander("Random Forest Report"):
        st.text(rf_report)
    with st.expander("Logistic Regression Report"):
        st.text(lr_report)
    
    # Combined accuracy chart
    st.markdown("### 📈 Model Accuracy Comparison")
    metrics = pd.DataFrame({
        'Model': ['Random Forest', 'Logistic Regression', 'CNN'],
        'Accuracy': [rf_acc, lr_acc, cnn_acc]
    })
    
    fig, ax = plt.subplots()
    ax.bar(metrics['Model'], metrics['Accuracy'], color=['#4facfe', '#00f2fe', '#8e44ad'])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    st.pyplot(fig)


elif menu == "ℹ️ About":
    st.header("ℹ️ About this Project")
    st.markdown("""
    This **Fake News Detector App** uses:
    - 🧠 Machine Learning (**Random Forest, Logistic Regression**)  
    - 🌐 Deep Learning (**1D CNN**)  
    - 🗞️ **TF-IDF + NLP** for classical model feature extraction 
    - 🔗 **Web Scraping (requests + BeautifulSoup)** for Link Detection
    - **Streamlit** for interactive GUI 

    ### Features:
    - Input analysis via **text or URL** 🌟  
    - Choose from **three different ML/DL models** - Real-time prediction and animation  
    - Colored, interactive interface  
    - Dataset preview and visualization  

    **👩‍💻 Developer:** Yashika Dutt
    """)

st.write("---")
st.markdown("<p style='text-align:center; color:grey;'>© 2025 Fake News Detector | Built with ❤️ using Streamlit</p>", unsafe_allow_html=True)
