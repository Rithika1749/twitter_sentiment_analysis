import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import pandas as pd

# Download necessary NLTK data (if not already downloaded)
@st.cache_resource
def download_nltk_data():
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet', quiet=True)

download_nltk_data()

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Preprocessing function (must be identical to the one used in training)
def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+|#\w+', '', text)
    emoji_pattern = re.compile("[" # Start of character group
                           "\U0001F600-\U0001F64F"  # emoticons
                           "\U0001F300-\U0001F5FF"  # symbols & pictographs
                           "\U0001F680-\U0001F6FF"  # transport & map symbols
                           "\U0001F1E0-\U0001F1FF"  # flags (iOS)
                           "\U00002702-\U000027B0"
                           "\U000024C2-\U0001F251"
                           "]+", flags=re.UNICODE)
    text = emoji_pattern.sub(r'', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = word_tokenize(text)
    processed_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(processed_tokens)

# Load the trained model and vectorizer
@st.cache_resource
def load_resources():
    try:
        with open('models/tfidf_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)

        # Assuming 'logistic_regression_model.pkl' is the saved model, adjust if different
        # You can make this dynamic if you saved the best_model_name previously
        with open('models/logistic_regression_model.pkl', 'rb') as f: # Adjust filename if your best model was different
            model = pickle.load(f)
        return vectorizer, model
    except FileNotFoundError:
        st.error("Model or vectorizer files not found. Please ensure 'models/tfidf_vectorizer.pkl' and 'models/logistic_regression_model.pkl' exist.")
        return None, None

vectorizer, model = load_resources()

# Streamlit App Title
st.title("Twitter Sentiment Analysis")
st.markdown("Classify tweets as Positive or Negative using a Machine Learning model.")

# Text input for tweet
tweet_input = st.text_area("Enter your tweet here:", "I really enjoyed this movie! What a great experience.")

# Prediction button
if st.button("Predict Sentiment"):
    if model and vectorizer:
        if tweet_input:
            # Preprocess and vectorize the input tweet
            processed_tweet = preprocess_text(tweet_input)
            vectorized_tweet = vectorizer.transform([processed_tweet])

            # Make prediction
            prediction = model.predict(vectorized_tweet)[0]

            # Get confidence score (if model supports predict_proba)
            confidence = 0.0
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(vectorized_tweet)[0]
                confidence = probabilities[prediction]

            # Display results
            st.subheader("Prediction:")
            if prediction == 1:
                st.success(f"Positive Sentiment (Confidence: {confidence:.2f})")
                st.balloons()
            else:
                st.error(f"Negative Sentiment (Confidence: {confidence:.2f})")

            st.write(f"Processed Text: {processed_tweet}")
        else:
            st.warning("Please enter some text to predict.")
    else:
        st.warning("Model or vectorizer not loaded. Check the console for errors.")

# Optional: Batch prediction with CSV upload (Advanced Feature)
st.markdown("\n---\n")
st.subheader("Batch Prediction (Optional)")
uploaded_file = st.file_uploader("Upload a CSV file for batch prediction (with a 'text' column)", type=["csv"])

if uploaded_file is not None:
    if model and vectorizer:
        df_batch = pd.read_csv(uploaded_file)
        if 'text' in df_batch.columns:
            st.write("Original Data:")
            st.dataframe(df_batch.head())

            df_batch['processed_text'] = df_batch['text'].apply(preprocess_text)
            X_batch = vectorizer.transform(df_batch['processed_text'])
            batch_predictions = model.predict(X_batch)

            df_batch['sentiment_prediction'] = batch_predictions
            df_batch['sentiment_label'] = df_batch['sentiment_prediction'].map({0: 'Negative', 1: 'Positive'})

            if hasattr(model, 'predict_proba'):
                batch_probabilities = model.predict_proba(X_batch)
                # Get probability of the predicted class
                df_batch['confidence'] = [batch_probabilities[i, pred] for i, pred in enumerate(batch_predictions)]

            st.subheader("Batch Prediction Results:")
            st.dataframe(df_batch[['text', 'sentiment_label', 'confidence']].head())

            csv = df_batch[['text', 'sentiment_label', 'confidence']].to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download Batch Results CSV",
                data=csv,
                file_name="batch_sentiment_results.csv",
                mime="text/csv",
            )
        else:
            st.error("CSV file must contain a 'text' column for prediction.")
    else:
        st.warning("Model or vectorizer not loaded. Cannot perform batch prediction.")
