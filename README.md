# 📧 Spam Email Detection

## Project Overview

This project implements a text classification pipeline to filter SMS messages into "spam" or "ham" (legitimate). It utilizes fundamental **Natural Language Processing (NLP)** techniques and the **Multinomial Naive Bayes (MNB)** algorithm for fast and effective classification.

The system is built as a college mini-project to demonstrate the entire ML workflow: from raw data preprocessing and feature engineering (TF-IDF) to model training and evaluation.

## 🛠️ Technology Stack

| Category             | Component       | Purpose                                                    |
|:---------------------|:----------------|:-----------------------------------------------------------|
| **Language**         | `Python 3.12.3` | Core implementation.                                       |
| **Numerical/Arrays** | `numpy`         | Efficient handling of numerical array data.                |
| **NLP**              | `nltk`          | Text preprocessing (tokenization, stemming).               |
| **Machine Learning** | `scikit-learn`  | MNB classifier, `TfidfVectorizer`, and evaluation metrics. |
| **Data Handling**    | `pandas`        | Data loading and preparation.                              |
| **Persistence**      | `joblib`        | Saving and loading the trained model and vectorizer.       |

## 🚀 Setup and Installation

### 1. Prerequisites

You must have Python 3.x installed.

Required to run the training script, predictor, and web backend.

---

### Create & Activate a Virtual Environment (Recommended)

Using a virtual environment keeps dependencies clean and isolated.

### **Step A — Create the virtual environment**

```bash
python -m venv venv
```

This will create a folder named `venv/` in your project directory.

---

### **Step B — Activate the virtual environment**

#### **Windows:**

```bash
venv\Scripts\activate
```

#### **macOS / Linux:**

```bash
source venv/bin/activate
```

You should now see `(venv)` in your terminal prompt

### 2. Dependencies
Once the virtual environment is active, install dependencies:

Install the required libraries using the provided `requirements.txt` (or install them manually):

```bash
pip install -r requirements.txt
```

### 3\. Data

Download the **SMS Spam Collection Dataset** (available on Kaggle or UCI) and place the CSV file (`spam.csv`) into the `data/` directory.

## ⚙️ How to Run

The project is structured into two main scripts: `train.py` (to build the initial model) and `predict.py` (to run the detector).

### Step 1: Train the Initial Model

This script loads the data, performs all preprocessing (TF-IDF), trains the Multinomial Naive Bayes model, evaluates it, and saves the resulting model files.

```bash
python train.py
```

*Output: `spam_model.joblib` and `tfidf_vectorizer.joblib`*

-----

### Step 2: Run the Detector with Active Learning

This script loads the saved model and starts an interactive session where you can test messages.

```bash
python predict.py
```

## 🌺 Run the WebUI Backend Server (API Mode)

```bash
python main.py
```


## 📊 Evaluation (Key Results)

The model was evaluated on a 20% test set:

```txt

Accuracy : 97.49%
Precision: 92.96%
Recall   : 88.00%
F1-score : 90.41%
Confusion Matrix:
[[955  10]
 [ 18 132]]

```

## ✨ Future Work

  * **Active Learning Integration:** Implement a real-time feedback loop using the `model.partial_fit()` method. When the model is uncertain about a prediction, it will query the user for the correct label, allowing the system to **adapt instantly** to new, unseen spam patterns.
  * **Algorithm Comparison:** Test and compare performance against other classifiers like Support Vector Machines (SVM) or Logistic Regression.
  * ~~**Web Deployment:** Deploy the model as a simple web application using Flask or Streamlit.~~

## 🎓 About Project

This project was created as a mini-project in the 5th semester of my graduation program.