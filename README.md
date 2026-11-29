# AI ScamShield — Complete Semester Project

AI ScamShield is a Streamlit web application for reviewing suspicious SMS/email text and phishing-like URLs. It includes user registration and sign-in, ML training and comparison, risk scoring, optional Generative AI explanations, SQLite history, report export, and model evaluation.

## Project files

```text
AI_ScamShield_Complete/
├── app.py
├── core.py
├── database.py
├── genai.py
├── requirements.txt
├── .env.example
├── README.md
├── data/          # created automatically; datasets are downloaded here
├── artifacts/     # created automatically; trained models and metrics
└── scamshield.db  # created automatically
```

## Requirements

- Python 3.10 or 3.11 recommended.
- Internet connection on first model training.
- Optional OpenAI API key for live GenAI explanations.

## Windows installation

Open PowerShell in the extracted project folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## Linux installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Start the application

```bash
streamlit run app.py
```

Streamlit will show the local URL, normally:

`http://localhost:8501`

Create an account on the first screen. Then open **Model Lab** and choose **Train / retrain models**. The first training run downloads the datasets and trains four candidate models. The best text model and best URL model are selected by held-out F1 score and saved under `artifacts/`. Later runs load the saved models.

## Enable live Generative AI explanations

Copy `.env.example` to `.env`, then add your API key:

```env
OPENAI_API_KEY=your_real_api_key
OPENAI_MODEL=gpt-4o-mini
```

Restart Streamlit after editing `.env`. If no key is set, the app uses a local evidence-based explanation. The ML classifiers still work. API use may cost money. Never commit `.env` or share your key.

## Features included

1. User registration and login with salted PBKDF2 password hashing.
2. Text classification using UCI SMS Spam Collection.
3. URL phishing classification using a labeled URL dataset.
4. Comparison of Logistic Regression and Multinomial Naive Bayes for each task.
5. Automatic selection using F1 score on a held-out test split.
6. Risk levels, detected indicators, and individual model outputs.
7. Optional OpenAI-powered explanations grounded in classifier evidence.
8. Local explanation fallback if the LLM key is missing or the provider fails.
9. Per-user analysis history stored in SQLite.
10. CSV history export and JSON report download.
11. Model metrics, confusion matrices, and detailed classification reports.

## Datasets and research notes

### SMS
The UCI SMS Spam Collection contains 5,574 English SMS messages labeled as ham or spam:
https://archive.ics.uci.edu/dataset/228/sms+spam+collection

The label is spam versus ham. Spam is not identical to fraud or scams. In your report and presentation, describe this component as spam-like message screening and explain this limitation.

### URLs
The URL dataset is documented in this repository:
https://github.com/RajaMuhammadAwais/phishing-url-dataset

Its README describes 200,000 records with columns `URL` and `Label`, where 1 is legitimate and 0 is phishing. The application maps these to 0 = legitimate and 1 = phishing for consistent positive-class metrics. The repository says its legitimate samples come from the UCI PhiUSIIL dataset and phishing samples from Phishing.Database. Review and cite the repository and its upstream sources in your academic report.

An additional peer-reviewed resource for future work is LegitPhish:
https://data.mendeley.com/datasets/hx4m73v2sf/2

## Evaluation methodology

- A stratified 80/20 train/test split is used with random state 42.
- Candidate models are compared separately for text and URLs.
- Precision, recall, F1, accuracy, confusion matrix, and classification report are saved.
- The best candidate is selected by F1 score.
- Use the test metrics shown by your own run in the final report. Do not invent or promise a particular accuracy.

## Risk score interpretation

The application uses the maximum positive-class model score from the submitted components, then adds a small transparent rule-based adjustment for detected indicators. It labels the result Low, Medium, or High. This is a prototype heuristic, not a calibrated probability of fraud. Do not call it a verified probability.

## Safety, privacy, and known limitations

- The application does not open, visit, or execute submitted URLs.
- The URL classifier checks learned URL-string patterns; it does not inspect website content, certificates, redirects, domain age, or live threat feeds.
- A low-risk prediction does not mean a message or website is safe.
- False positives and false negatives are possible.
- User accounts and history are stored locally in SQLite. This is suitable for a local course demonstration, not a production multi-user deployment.
- If live GenAI is enabled, submitted analysis content is sent to the configured model provider. Do not submit passwords, OTPs, bank details, or private messages.
- Use a current, approved dataset version and record its source, download date, and license in the final report.

## Suggested demo sequence

1. Register a new user.
2. Open Model Lab and train all models.
3. Show candidate model comparison and confusion matrices.
4. Analyze a suspicious prize message and a suspicious-looking sample URL.
5. Analyze an ordinary message.
6. Show detected indicators and the explanation.
7. Open History & Reports and export CSV.
8. Download one JSON report.
9. Explain the dataset limitations and evaluation metrics.

## Troubleshooting

**Dataset download failed:** Check internet access and retry. The data is downloaded automatically the first time training is run.

**Model training is slow:** Close other heavy applications. The URL dataset is sampled to a maximum of 50,000 records for training.

**OpenAI explanation does not work:** Check the API key, model access, billing, and internet. The local explanation fallback should still work.

**Models need retraining:** Delete the files inside `artifacts/` and train again from Model Lab.
