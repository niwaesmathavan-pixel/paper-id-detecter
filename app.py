import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

st.title("📧 Real-Time Spam Detector")
st.write("This model is trained on 5,500+ real SMS messages.")

# 1. LOAD REAL DATA (From a public URL)
@st.cache_data
def load_data():
    # This URL contains the famous "SMS Spam Collection" dataset
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    # It is tab-separated, so we use sep='\t'
    df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])
    return df

with st.spinner("Training the Brain..."):
    df = load_data()
    
    # 2. CONVERT WORDS TO NUMBERS
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df['message'])
    y = df['label']

    # 3. TRAIN THE MODEL
    model = MultinomialNB()
    model.fit(X, y)

st.success("Model Trained Successfully!")

# 4. THE APP INTERFACE
user_input = st.text_area("Enter a message to classify:")

if st.button("Check Message"):
    if user_input:
        user_vec = vectorizer.transform([user_input])
        prediction = model.predict(user_vec)
        
        if prediction[0] == 'spam':
            st.error(f"🚨 SPAM DETECTED")
        else:
            st.success(f"✅ Looks Safe")
