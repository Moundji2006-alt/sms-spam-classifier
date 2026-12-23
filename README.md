# SMS Spam Classifier

A machine learning app that predicts whether a text message is spam.
Built with Python, scikit-learn and Streamlit.

![The app marking a message as spam](screenshot.png)

## Results

Tested on 1,035 messages the model had not seen:

| Metric | Score |
|---|---|
| Accuracy | 98.2% |
| Spam precision | 96.7% |
| Spam recall | 88.5% |

Always answering "not spam" would already get 87.3% accuracy,
so I focused on precision and recall.

## How it works

1. Remove duplicate messages so none appear in both training and test data
2. Turn the text into numbers with TF-IDF
3. Classify with Naive Bayes

I compared three models with 5-fold cross-validation. Logistic Regression
caught more spam (93% against 88%), but its precision was lower (90% against
99%). I chose Naive Bayes (alpha=0.1) because blocking a real message is
worse than letting some spam through.

## Limitations

The training data is old, so newer scams can get through. For example,
"Your parcel is held, pay £1.99 to release it" got a spam score of only 5%.
Newer training examples would be the next improvement.

## Run it

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Data

[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)