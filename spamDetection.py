import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import streamlit as st

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("spam.csv")

# Remove duplicates
data.drop_duplicates(inplace=True)

# Rename labels
data["Category"] = data["Category"].replace(
    ["ham", "spam"], ["Not spam", "Spam"]
)

# Features and labels
messages = data["Message"]
categories = data["Category"]

# Train test split
mess_train, mess_test, cat_train, cat_test = train_test_split(
    messages, categories, test_size=0.2, random_state=42
)

# -----------------------------
# Text Vectorization
# -----------------------------
cv = CountVectorizer(stop_words="english")

features_train = cv.fit_transform(mess_train)

# -----------------------------
# Model Training
# -----------------------------
model = MultinomialNB()
model.fit(features_train, cat_train)

# Model Accuracy
features_test = cv.transform(mess_test)
accuracy = model.score(features_test, cat_test)

# -----------------------------
# Prediction Function
# -----------------------------
def predict(message):
    input_data = cv.transform([message])
    prediction = model.predict(input_data)
    return prediction[0]   # return string instead of array


# =============================
# STREAMLIT UI
# =============================

st.set_page_config(page_title="Spam Detector", page_icon="📧")

st.title("📧 Email Spam Detection")
st.write("Enter a message and check whether it is Spam or Not Spam.")


# User input
input_mess = st.text_input("Enter Message Here")

# Button
if st.button("Validate"):

    if input_mess.strip() != "":

        result = predict(input_mess)

        # Colored output
        if result == "Spam":
            st.error("🚨 This message is SPAM")
        else:
            st.success("✅ This message is NOT SPAM")

    else:
        st.warning("⚠️ Please enter a message first.")