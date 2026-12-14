# Phishing URL Detection (Final Semester Micro Project)

A complete **Phishing URL Detection** system combining **DSA I (Strings)**, **Cybersecurity**, and **Machine Learning** using a balanced 40,000-URL dataset combined from the **Kaggle Phishing Site URLs** and **UCI PhiUSIIL Phishing URL** datasets.

## Topics & Implementation Mapping

### 1. DSA I (Strings)
- Prefix Tree (Trie) for phishing keyword detection.
- Single-Pass Lexer for URL character analysis.
- Shannon Entropy for detecting random URLs.
- Levenshtein Edit Distance for brand typo detection.
- IP Address String Parser.

### 2. Cybersecurity
- URL length and hostname analysis.
- Special character anomaly detection.
- Protocol and infrastructure analysis.
- WHOIS domain age lookup.

### 3. Machine Learning
- Logistic Regression.
- Decision Tree.
- Random Forest.
- Gradient Boosting.
- Hybrid Lexical + Character N-gram TF-IDF model.
- Performance evaluation using accuracy, precision, recall, F1-score and ROC-AUC.

## Project Structure

```text
micro project/
├── app.py
├── run_pipeline.py
├── requirements.txt
├── data/
├── models/
├── reports/
├── src/
│   ├── dsa_utils.py
│   ├── feature_extractor.py
│   ├── download_dataset.py
│   ├── analyze_features.py
│   ├── train_model.py
│   └── predict.py
├── templates/
│   └── index.html
└── tests/
    └── test_feature_extractor.py
```

## Setup & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline

```bash
python run_pipeline.py --whois
```

### 3. Classify a URL

```bash
python -m src.predict "http://192.168.1.10/paypal/login/verify.php"
```

### 4. Launch Web Dashboard

```bash
python app.py
```

Open your browser and visit:

http://127.0.0.1:5000

### 5. Run Unit Tests

```bash
python -m pytest -v
```