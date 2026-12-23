import pandas as pd
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

messages = pd.read_csv("data/SMSSpamCollection", sep="\t",
                       names=["label", "text"], quoting=3)
messages = messages.drop_duplicates()

# 1 = spam, 0 = ham
is_spam = (messages["label"] == "spam").astype(int)

# same split as train.py, and we don't touch the test part here
X_train, X_test, y_train, y_test = train_test_split(
    messages["text"], is_spam,
    test_size=0.2, random_state=42, stratify=is_spam)

models = {
    "Naive Bayes (alpha=1)": MultinomialNB(),
    "Naive Bayes (alpha=0.1)": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(class_weight="balanced"),
}

for name, model in models.items():
    # the pipeline re-learns the words in each round, so no leakage
    pipeline = make_pipeline(TfidfVectorizer(), model)
    scores = cross_validate(pipeline, X_train, y_train, cv=5,
                            scoring=["precision", "recall", "f1"])
    print(name)
    print("  precision:", round(scores["test_precision"].mean(), 3))
    print("  recall:   ", round(scores["test_recall"].mean(), 3))
    print("  f1:       ", round(scores["test_f1"].mean(), 3))