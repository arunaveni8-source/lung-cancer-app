# 🫁 Lung Cancer Risk Predictor

A web app that estimates lung cancer risk using **Logistic Regression**
(supervised machine learning), based on age, gender, area type (city/village),
family history, smoking, and common symptoms.

> ⚠️ Educational demo only — trained on synthetic data. Not a medical
> diagnostic tool. Replace with a real clinical dataset before any real use.

## Files
- `app.py` — Streamlit web app (the UI users interact with)
- `train_model.py` — trains the Logistic Regression model, saves it as `.pkl` files
- `lung_cancer_model.pkl` / `lung_cancer_scaler.pkl` — pre-trained model (already included)
- `requirements.txt` — Python dependencies

## 1. Run locally (test on your own computer)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Browser open aagum automatic ah, `http://localhost:8501` la app kaanum.

## 2. Push to GitHub
```bash
cd lung_cancer_app
git init
git add .
git commit -m "Lung cancer risk predictor app"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

## 3. Host for FREE on Streamlit Community Cloud
1. Go to **https://share.streamlit.io** and sign in with your GitHub account.
2. Click **"New app"**.
3. Select your repo, branch (`main`), and set **Main file path** to `app.py`.
4. Click **Deploy**.
5. Konja neram la (1-2 mins) live link kidaikum — example:
   `https://your-app-name.streamlit.app`
   Idha yaarukum share pannalam, browser la open pannitu use pannuvanga.

## 4. (Optional) Host on other platforms
- **Render.com** / **Railway.app**: connect GitHub repo, set start command:
  `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- **Hugging Face Spaces**: create a new Space → SDK: Streamlit → push these
  same files.

## Retraining on real data
Open `train_model.py`, replace the `generate_synthetic_data()` call with:
```python
df = pd.read_csv("your_real_dataset.csv")
```
Make sure your CSV has the same column names listed in `FEATURE_COLUMNS`
and a target column `LUNG_CANCER` (0 = No, 1 = Yes). Then run:
```bash
python3 train_model.py
```
This regenerates `lung_cancer_model.pkl` and `lung_cancer_scaler.pkl` —
push the updated files to GitHub and the deployed app will use the new model.
