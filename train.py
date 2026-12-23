import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix

messages = pd.read_csv("data/SMSSpamCollection", sep="\t",
                       names=["label", "text"], quoting=3)
messages = messages.drop_duplicates()

X_train, X_test, y_train, y_test = train_test_split(
    messages["text"], messages["label"],
    test_size=0.2, random_state=42, stratify=messages["label"])

# alpha=0.1 gave the best balance in compare.py
model = make_pipeline(TfidfVectorizer(), MultinomialNB(alpha=0.1))
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))
print(classification_report(y_test, predictions, digits=3))

# save the vectorizer and model together so the app can use them
joblib.dump(model, "spam_model.joblib")
print("Saved spam_model.joblib")

# quick try with my own messages
my_messages = [
    "Hey, are we still meeting at the library at 3?",
    "Congratulations! You have won a free prize. Call now to claim",
]
for text, label in zip(my_messages, model.predict(my_messages)):
    print(label, "->", text)