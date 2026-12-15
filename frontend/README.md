# PatientGraph AI — Streamlit Demo UI

Standalone frontend demo dashboard for **PatientGraph AI** communicating strictly with the FastAPI backend (`http://127.0.0.1:8000`) over REST.

## Setup

If `streamlit` and `requests` are not already installed in your virtual environment:

```powershell
.\venv\Scripts\python.exe -m pip install -r frontend/requirements.txt
```

## Run Instructions

1. Start the FastAPI backend in one terminal:

```powershell
.\venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

2. Start the Streamlit frontend in a second terminal:

```powershell
.\venv\Scripts\python.exe -m streamlit run frontend/app.py
```

3. Open `http://localhost:8501` in your browser. For the **Human Review** section, enter your locally configured `REVIEW_API_KEY` (`X-Review-API-Key`).
