# Bangla Social Media Sentiment Analyzer (SentNoB)

Course Project for **CSE 466.1 Fall 2026** — East Delta University  
**Instructor:** Arshiana Shamir, Lecturer, Department of CSE

## Team Members
- **Raiyan Solaiman Alvi** (`233003012`)
- **Sumaya Pervin** (`233028112`)
- **Tawhid Bin Tayub Jasem** (`233027112`)

## Overview
This project builds a complete, leakage-free machine learning pipeline and interactive Streamlit web application to classify noisy Bangla social media comments into **Neutral (`0`)**, **Positive (`1`)**, and **Negative (`2`)** using the **SentNoB** dataset (Islam et al., EMNLP 2021).

### Key Data Quality Finding
Exploratory data analysis revealed that the raw official SentNoB CSV splits contain exact duplicate rows, **226 unique texts with conflicting labels**, and **361 exact overlaps between Train and Test (22.8% of Test)**. Our pipeline globally cleans, removes conflicts, deduplicates, and re-splits into a **zero-leakage stratified 80 / 10 / 10 split** (`random_state=42`):
- **Clean Train:** `10,400` comments
- **Clean Validation:** `1,300` comments
- **Clean Test:** `1,301` comments

### Model Comparison (Clean Deduplicated Split)
| Model | Val Macro F1 | Test Accuracy | Test Macro F1 | Test Macro AUC |
|---|---:|---:|---:|---:|
| Dummy Classifier (Baseline) | 0.196 | 0.418 | 0.197 | 0.500 |
| Multinomial NB (Word TF-IDF) | 0.573 | 0.635 | 0.570 | 0.795 |
| Logistic Regression (Word TF-IDF) | 0.604 | 0.653 | 0.635 | 0.819 |
| Linear SVM (Word+Char TF-IDF) | 0.594 | 0.665 | 0.608 | 0.836 |
| **Logistic Regression (Word+Char TF-IDF)** | **0.609** | **0.669** | **0.648** | **0.840** |

## Project Structure
```text
sentnob-bangla-sentiment/
├── data/
│   ├── raw/                  # Official SentNoB Train.csv, Val.csv, Test.csv
│   └── processed/            # Clean deduplicated splits (created by data_pipeline.py)
├── models/                   # Saved trained pipelines + metadata JSON
├── outputs/
│   ├── figures/              # EDA, Confusion Matrix, ROC/PR, Ablation, Interpretability
│   └── tables/               # CSV & JSON results, tuning logs, error analysis
├── notebooks/
│   └── BanglaBERT_SentNoB_Colab.ipynb  # Optional Colab T4 GPU Transformer fine-tuning
├── src/
│   ├── eda.py                # Data inspection & 4 EDA figures
│   ├── data_pipeline.py      # Cleaning, conflict removal, deduplication & splitting
│   ├── train_ml.py           # Baseline + ML models, tuning, ablation & leakage proof
│   ├── evaluate.py           # Classification report, plots, error analysis & coefficients
│   └── make_workflow_diagram.py  # Generates methodology_workflow.png for Report Sec 4.1
├── app.py                    # Streamlit web application
├── requirements.txt          # Exact pinned Python package versions
└── README.md
```

## Quick Start (Single Command to Launch App)
```powershell
pip install -r requirements.txt
streamlit run app.py
```

The app loads the pre-trained saved model directly from `models/best_model.joblib` — **it does not retrain on startup**.

## Reproduce Full Pipeline
```powershell
python src/eda.py
python src/data_pipeline.py
python src/train_ml.py
python src/evaluate.py
```

## References
- Islam, K. I., Kar, S., Islam, M. S., & Amin, M. R. (2021). *SentNoB: A Dataset for Analysing Sentiment on Noisy Bangla Texts*. Findings of EMNLP 2021. https://github.com/KhondokerIslam/SentNoB
