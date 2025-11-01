Anomaly Detection in Server Logs (Full Project)

Overview
- Trains an ensemble anomaly detector using TF/Keras Autoencoder + IsolationForest on log text features.
- Tries to download the LogHub HDFS dataset from Zenodo; if unavailable, generates synthetic logs.
- Exposes a Flask API for training, detection, visualization, and webhook alerts.

Quickstart (local CPU)
1. Create venv and install dependencies:
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
2. Train models (this will download dataset or synthesize logs):
   python scripts/train_models.py --out models --ae-epochs 8
3. Run the server:
   python app.py
4. API endpoints:
   - POST /train (form: ae_epochs)
   - POST /detect (JSON {"lines": [...] } or file upload 'file')
   - POST /visualize (same input; returns PNG)
   - POST /webhook-alert (receives alerts)

Notes
- Autoencoder is intentionally small for CPU runs. Increase epochs/model size for larger datasets.
- First run will download sentence models if needed; internet is required for downloads.
