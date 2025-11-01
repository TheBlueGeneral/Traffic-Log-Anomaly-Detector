#!/usr/bin/env python3
import argparse, os, json
from data_loader import load_hdfs_npz, generate_synthetic_logs
from preprocess import to_dataframe
from models import EnsembleAnomalyDetector

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='models')
    p.add_argument('--ae-epochs', type=int, default=8)
    args = p.parse_args()

    logs = load_hdfs_npz('data')
    if not logs or len(logs) < 100:
        logs = generate_synthetic_logs('data', n=20000)
    df = to_dataframe(logs)
    texts = df['normalized'].tolist()
    model = EnsembleAnomalyDetector()
    print('Training models (this may take time on CPU).')
    model.fit(texts, ae_epochs=args.ae_epochs, model_dir=args.out)
    print('Done. Models saved to', args.out)

if __name__ == '__main__':
    main()
