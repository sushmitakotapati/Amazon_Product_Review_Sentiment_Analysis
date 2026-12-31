# Amazon Product Review Sentiment Analysis
Codomax Week 3 project. TF-IDF + Logistic Regression classifies reviews as positive or negative.

## Dataset
reviews.csv contains 200 unique synthetic English review examples generated from templates (100 per class). These are not real Amazon customer reviews. Results are illustrative and may not generalize to real reviews, sarcasm or mixed sentiment. Use a properly licensed real labeled dataset for stronger evaluation.

## Run
pip install -r requirements.txt
python sentiment_analysis.py

The script cleans text, uses a stratified train/test split, trains a TF-IDF pipeline, reports accuracy and F1, saves a confusion matrix and model, and predicts new review sentiment. Type exit to finish.
