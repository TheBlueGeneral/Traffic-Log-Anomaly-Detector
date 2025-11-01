from flask import Flask, request, jsonify, send_file, render_template
import os, io, requests
from data_loader import load_hdfs_npz, generate_synthetic_logs
from preprocess import to_dataframe, normalize_line
from models import EnsembleAnomalyDetector
import matplotlib.pyplot as plt
import pandas as pd
import joblib

app = Flask(__name__, template_folder='templates')
MODEL_DIR = 'models'
detector = EnsembleAnomalyDetector()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/train', methods=['GET','POST'])
def train():
    if request.method == 'GET':
        return jsonify({'status':'ok', 'message':'POST to train with form field ae_epochs'})
    ae_epochs = int(request.form.get('ae_epochs', 8))
    logs = load_hdfs_npz('data')
    if not logs or len(logs) < 100:
        logs = generate_synthetic_logs('data', n=20000)
    df = to_dataframe(logs)
    texts = df['normalized'].tolist()
    detector.fit(texts, ae_epochs=ae_epochs, model_dir=MODEL_DIR)
    return jsonify({'status':'trained', 'n': len(texts)})

@app.route('/detect', methods=['POST'])
def detect():
    if 'file' in request.files:
        content = request.files['file'].read().decode('utf-8').splitlines()
    else:
        payload = request.get_json() or {}
        content = payload.get('lines') or payload.get('logs') or []
    if isinstance(content, str):
        content = content.splitlines()
    if len(content) == 0:
        return jsonify({'error':'no logs provided'}), 400
    try:
        detector.load(MODEL_DIR)
    except Exception as e:
        return jsonify({'error':'models not loaded; train first', 'detail': str(e)}), 400
    df = to_dataframe(content)
    texts = df['normalized'].tolist()
    scores, iso, rec = detector.score(texts)
    df['anomaly_score'] = scores
    df['is_anomaly'] = df['anomaly_score'] > 0.5
    anomalies = df[df['is_anomaly']].to_dict(orient='records')
    webhook = os.getenv('ALERT_WEBHOOK')
    if webhook and len(anomalies):
        try:
            requests.post(webhook, json={'anomalies': anomalies[:50]}, timeout=5)
        except Exception as e:
            print('Webhook failed:', e)
    return jsonify({'n': len(texts), 'anomalies': anomalies[:200]})

@app.route('/visualize', methods=['POST','GET'])
def visualize():
    if request.method == 'GET':
        return jsonify({'info':'POST logs or upload file to get anomaly density PNG'})
    if 'file' in request.files:
        content = request.files['file'].read().decode('utf-8').splitlines()
    else:
        payload = request.get_json() or {}
        content = payload.get('lines') or []
    if isinstance(content, str):
        content = content.splitlines()
    if len(content) == 0:
        return jsonify({'error':'no logs provided'}), 400
    try:
        detector.load(MODEL_DIR)
    except Exception as e:
        return jsonify({'error':'models not loaded; train first', 'detail': str(e)}), 400
    df = to_dataframe(content)
    texts = df['normalized'].tolist()
    scores, _, _ = detector.score(texts)
    df['score'] = scores
    df['is_anom'] = df['score'] > 0.5
    window = max(1, int(len(df) * 0.02))
    density = df['is_anom'].rolling(window).mean().fillna(0)
    plt.figure(figsize=(10,4))
    plt.plot(density.values)
    plt.title('Anomaly density (rolling)')
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    return send_file(buf, mimetype='image/png', download_name='anomaly_density.png')

@app.route('/webhook-alert', methods=['POST'])
def webhook_alert():
    data = request.get_json() or {}
    print('Received webhook alert:', data)
    return jsonify({'received': True})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
