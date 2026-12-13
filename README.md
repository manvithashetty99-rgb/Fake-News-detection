# Fake News Detection

An NLP pipeline that classifies news articles as **real or fake**, with a careful evaluation: duplicate removal, data-leakage checks, a four-model comparison, a test on unseen subject areas, and a Gradio app that accepts pasted text, a URL, or a screenshot (OCR).

## Results

Dataset: Kaggle "Fake and Real News" (ISOT), 44,898 articles. After removing duplicates and empty texts, 38,492 articles remain.

| Setup | Result |
|---|---|
| Basic approach (headline only, duplicates and leakage left in) | 95.5% accuracy, not trustworthy |
| Headline only, cleaned (best: Linear SVM) | F1 0.951 |
| Full text, source leak removed (best: Linear SVM / Passive Aggressive) | F1 about 0.990 |
| **Final Logistic Regression, held-out test set (7,699 articles)** | **98.8% accuracy, F1 0.987 (fake) / 0.989 (real)** |
| **Unseen subject areas** (Logistic Regression) | **93.4% accuracy, 93.3% balanced accuracy** |

Models compared: Naive Bayes, Logistic Regression, Linear SVM, Passive Aggressive (TF-IDF features, 5-fold cross-validation).

## What makes this more than a basic classifier

- **Leakage found and fixed:** 99.2% of real articles contain the "(Reuters)" tag and none of the fake ones do. The tag is stripped so the model learns from content.
- **No train/test contamination:** duplicates removed before splitting, and TF-IDF is fitted only on training data (via a `Pipeline`).
- **Honest generalisation test:** trained on some subject areas, tested on others. Accuracy drops from about 99% to about 93%.
- **Explainable:** each prediction shows the words that drove it, plus a real probability (checked with a calibration curve).
- **Error analysis:** confusion matrix, most influential words, and a look at misclassified articles.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook fake_news_detection.ipynb
```

Download `Fake.csv` and `True.csv` from Kaggle ("Fake and Real News Dataset") and place them next to the notebook (zipped or not). Run all cells. Set `LAUNCH_APP = True` in section 10 to start the web app.

An optional DistilBERT fine-tuning section (section 11) is disabled by default; enable it on a GPU runtime such as Google Colab.

## Limitations

- Trained mostly on US political news from 2015-2018 from a small set of sources.
- Labels are source-based, not fact-checked, so the model learns writing style and source habits, not truth.
- It cannot verify facts, and very short inputs are unreliable.

## Tech stack

Python, scikit-learn, pandas, NumPy, Matplotlib, Seaborn, Gradio, BeautifulSoup, pytesseract
