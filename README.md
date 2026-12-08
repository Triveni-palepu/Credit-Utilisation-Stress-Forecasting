# Credit Utilisation and Stress Forecasting

A recreated educational Python and machine-learning project inspired by the project title and technologies listed in the resume. This is **not the original lost source code**.

## Dataset warning
`data/credit_stress_dataset.csv` is synthetic practice data generated for this demo. The labels are illustrative, not real customer/bank records and not validated financial-risk outcomes. Do not use this project for actual lending or financial decisions.

## Features
- Credit utilisation and debt ratio calculations
- Exploratory data analysis and charts
- Random Forest classification
- Streamlit interface for trying sample inputs

## Project structure
- `app.py` — Streamlit application
- `train_model.py` — model training and evaluation
- `exploratory_analysis.py` — data exploration and charts
- `data/credit_stress_dataset.csv` — synthetic dataset
- `models/credit_stress_model.pkl` — generated after training
- `requirements.txt` — dependencies

## Run locally
Use Python 3.10+:
```bash
pip install -r requirements.txt
python train_model.py
python exploratory_analysis.py
streamlit run app.py
```

## Push to GitHub
Create an empty GitHub repository, then run these commands in this folder:
```bash
git init
git add .
git commit -m "Add credit utilisation and stress forecasting project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```
Replace the URL with your own repository URL. Never upload private financial/customer data.
