# 📄 Document Classifier using Machine Learning

## 📌 Project Overview

This project is a Machine Learning based Document Classifier built using Python and Scikit-learn. It classifies a given text document into one of the following categories:

- 🏏 Sports
- 💻 Technology
- 🏛 Politics
- 💼 Business

The project uses the TF-IDF Vectorizer for feature extraction and the Multinomial Naive Bayes algorithm for classification.

---

## 🚀 Features

- Train a text classification model
- Predict document categories
- Uses TF-IDF Vectorization
- Uses Multinomial Naive Bayes
- Easy to use command-line interface

---

## 🛠 Technologies Used

- Python
- Pandas
- Scikit-learn
- Joblib

---

## 📂 Project Structure

```
Document_Classifier/
│
├── dataset/
│   └── data.csv
├── train.py
├── predict.py
├── model.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📦 Installation

Clone the repository:

```bash
git clone <repository-url>
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

```bash
python3 train.py
```

---

## ▶️ Run Prediction

```bash
python3 predict.py
```

Example:

```
Enter a sentence:
Python is used in Artificial Intelligence.

Predicted Category:
Technology
```

---

## 📊 Machine Learning Algorithm

- TF-IDF Vectorizer
- Multinomial Naive Bayes

---

## 👨‍💻 Author

Tanvi Gupta