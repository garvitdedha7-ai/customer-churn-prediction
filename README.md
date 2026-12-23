# Telecom Customer Churn Prediction

Train on Google Colab, deploy on Streamlit Community Cloud.

## Files
- `Churn_Prediction_Colab.ipynb` : full workflow (EDA, 4 models, tuning, evaluation, saves the model)
- `app.py` : Streamlit prediction app
- `model/churn_model.joblib` : trained model (replace it if you retrain)
- `requirements.txt` : library versions (must match the versions used to train)
- `data/Telco-Customer-Churn.csv` : dataset

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Deploy
Push this folder to a public GitHub repo, then create an app on share.streamlit.io with main file `app.py`.
