# Phishing URL Detection (Final Semester Micro Project)

A complete **Phishing URL Detection** system combining **DSA I (Strings)**, **Cybersecurity**, and **Machine Learning** using a balanced 40,000-URL dataset combined from the **Kaggle Phishing Site URLs** and **UCI PhiUSIIL Phishing URL** datasets.

## Topics & Implementation Mapping

1. **DSA I (Strings)** — [`src/dsa_utils.py`](src/dsa_utils.py)
   - **Prefix Tree (Trie)** (`KeywordTrie`): Multi-pattern substring matching to detect phishing keywords (`login`, `verify`, `secure`, `webscr`, etc.) and impersonated brand names in $O(n \cdot L_{\max})$ time.
   - **Single-Pass Lexer** (`single_pass_char_stats`): $O(n)$ scanner counting dots, hyphens, underscores, `@`, `?`, `=`, `&`, `%`, digits, uppercase letters, and longest consecutive digit runs.
   - **Shannon Entropy** (`shannon_entropy`): Frequency-map entropy $H(X) = -\sum p_i \log_2 p_i$ to flag random/obfuscated hostnames and DGA URLs.
   - **Levenshtein Edit Distance** (`min_edit_distance`): Space-optimized DP to detect 1-character brand typosquatting (e.g., `paypa1.com` vs `paypal.com`).
   - **IP Address String Parser** (`is_ip_address`): Detects dotted IPv4, integer/hex IPv4, and IPv6 hostnames.

2. **Cybersecurity** — [`src/feature_extractor.py`](src/feature_extractor.py)
   - Length analysis (`url_length`, `hostname_length`, `path_length`, `query_length`, `tld_length`)
   - Special character anomalies (`@` masking, excessive subdomains, hyphens in domain, Punycode `xn--`)
   - Protocol & infrastructure signals (`uses_https`, non-standard ports, URL shorteners, high-risk TLDs)
   - Live **WHOIS Domain Age** lookup (`lookup_domain_age_days`) for real-time URL inspection, log-odds risk calibration, and sampled comparison.

3. **Machine Learning** — [`src/train_model.py`](src/train_model.py)
   - Benchmarks **Logistic Regression**, **Decision Tree**, **Random Forest**, **Gradient Boosting**, and a **Hybrid (Lexical + Character N-gram TF-IDF)** pipeline with 5-fold Stratified Cross-Validation and an 80/20 stratified test split.
   - Outputs accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, and feature importance charts in `reports/`.

## Project Structure

```text
e:\micro project\
├── app.py                     # Flask web dashboard (scanner, analysis, accuracy report)
├── run_pipeline.py            # End-to-end download -> analyze -> train runner
├── requirements.txt
├── data/                      # Kaggle + UCI datasets & extracted features (generated)
├── models/                    # Saved best classifier bundle (generated)
├── reports/                   # Text/JSON reports & matplotlib charts (generated)
├── src/
│   ├── dsa_utils.py           # Trie, single-pass char scanner, entropy, DP edit distance
│   ├── feature_extractor.py   # 32 scheme-agnostic lexical/DSA features + WHOIS domain age
│   ├── download_dataset.py    # Downloads Kaggle + UCI Phishing URL datasets
│   ├── analyze_features.py    # Comparative analysis (Phishing vs Safe URLs)
│   ├── train_model.py         # Trains & benchmarks 5 ML classifiers
│   └── predict.py             # CLI & API prediction with WHOIS calibration & explanations
├── templates/
│   └── index.html             # Web UI dashboard
└── tests/
    └── test_feature_extractor.py
```

## Setup & Usage

1. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

2. **Run the full pipeline** (downloads UCI dataset, runs feature comparison, trains models):
   ```powershell
   python run_pipeline.py --whois
   ```

3. **Classify a URL via CLI**:
   ```powershell
   python -m src.predict "http://192.168.1.10/paypal/login/verify.php"
   ```

4. **Launch the Web Dashboard**:
   ```powershell
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.

5. **Run unit tests**:
   ```powershell
   python -m pytest -v
   ```
