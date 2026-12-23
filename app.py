import joblib
import streamlit as st

# load the model we saved in train.py
model = joblib.load("spam_model.joblib")

st.title("SMS Spam Classifier")
st.write("Paste a text message and the model will guess if it is spam.")

message = st.text_area("Message")

if st.button("Check message"):
    if message.strip() == "":
        st.warning("Please type a message first.")
    else:
        # find which column holds the spam probability
        spam_column = list(model.classes_).index("spam")
        spam_score = model.predict_proba([message])[0][spam_column]

        if spam_score >= 0.5:
            st.error(f"Spam (spam score: {spam_score:.0%})")
        else:
            st.success(f"Not spam (spam score: {spam_score:.0%})")

st.caption("Trained on the UCI SMS Spam Collection. It can make mistakes.")