import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

st.title("🤖 ML-Powered Spam Detector")

# 1. TEACH THE BRAIN (Training Data)
# In a real project, you would load this from a CSV file.
data = {
    'text': [
        "Win free cash now", "Claim your prize", "Urgent money transfer", # Spam
        "Meeting at 3pm", "Hey how are you", "Can we grab lunch?"       # Not Spam
    ],
    'label': ['spam', 'spam', 'spam', 'ham', 'ham', 'ham']
}
df = pd.DataFrame(data)

# 2. CONVERT WORDS TO NUMBERS (Vectorization)
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['text'])
y = df['label']

# 3. TRAIN THE MODEL
model = MultinomialNB()
model.fit(X, y)

# 4. THE APP INTERFACE
user_input = st.text_area("Enter a message to classify:")

if st.button("Check Message"):
    if user_input:
        # We must treat user input exactly like training data
        user_vec = vectorizer.transform([user_input])
        prediction = model.predict(user_vec)
        
        if prediction[0] == 'spam':
            st.error(f"🚨 This looks like SPAM!")
        else:
            st.success(f"✅ This looks Safe (Ham).")