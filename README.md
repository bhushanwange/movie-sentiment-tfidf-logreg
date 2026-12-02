# Movie Review Sentiment Classifier (TF-IDF + Logistic Regression)

A Jupyter Notebook implementing an NLP sentiment analysis workflow using NLTK text preprocessing, TF-IDF vectorization, and Logistic Regression.

## Steps Covered
1. Loaded the labeled movie review dataset (`movie_reviews.csv`).
2. Preprocessed reviews via lowercasing, stop-word removal, and lemmatization.
3. Transformed cleaned reviews into TF-IDF feature vectors.
4. Split data into training and testing sets and trained a Logistic Regression model.
5. Evaluated test accuracy and displayed the full classification report.

## How to Run
```bash
pip install pandas scikit-learn nltk ipykernel