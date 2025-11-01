import os, joblib, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import IsolationForest
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping

def build_autoencoder(input_dim, latent_dim=64):
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(256, activation='relu')(inp)
    x = layers.Dense(128, activation='relu')(x)
    z = layers.Dense(latent_dim, activation='relu')(x)
    x = layers.Dense(128, activation='relu')(z)
    x = layers.Dense(256, activation='relu')(x)
    out = layers.Dense(input_dim, activation='linear')(x)
    ae = models.Model(inp, out)
    ae.compile(optimizer=optimizers.Adam(1e-3), loss='mse')
    return ae

class EnsembleAnomalyDetector:
    def __init__(self):
        self.vec = TfidfVectorizer(max_features=2000, ngram_range=(1,2))
        self.iso = None
        self.ae = None

    def fit(self, texts, ae_epochs=10, model_dir='models'):
        os.makedirs(model_dir, exist_ok=True)
        X = self.vec.fit_transform(texts).toarray()
        # Isolation Forest
        self.iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
        self.iso.fit(X)
        joblib.dump(self.iso, os.path.join(model_dir, 'isoforest.joblib'))
        joblib.dump(self.vec, os.path.join(model_dir, 'tfidf.joblib'))
        # Autoencoder
        ae = build_autoencoder(X.shape[1], latent_dim=64)
        es = EarlyStopping(monitor='loss', patience=3, restore_best_weights=True)
        ae.fit(X, X, epochs=ae_epochs, batch_size=128, callbacks=[es], verbose=1)
        ae.save(os.path.join(model_dir, 'autoencoder.keras'))
        self.ae = ae
        print('Models saved to', model_dir)

    def load(self, model_dir='models'):
        from tensorflow.keras.models import load_model
        self.iso = joblib.load(os.path.join(model_dir, 'isoforest.joblib'))
        self.vec = joblib.load(os.path.join(model_dir, 'tfidf.joblib'))
        self.ae = load_model(os.path.join(model_dir, 'autoencoder.keras'))

    def score(self, texts):
        X = self.vec.transform(texts).toarray()
        iso_scores = -self.iso.decision_function(X)  # higher -> more anomalous
        recon = self.ae.predict(X)
        rec_err = np.mean((X - recon)**2, axis=1)
        # Normalize and combine
        iso_n = (iso_scores - iso_scores.min()) / (iso_scores.ptp()+1e-9)
        rec_n = (rec_err - rec_err.min()) / (rec_err.ptp()+1e-9)
        score = 0.5*iso_n + 0.5*rec_n
        return score, iso_scores, rec_err

    def detect(self, texts, threshold=0.5):
        score, _, _ = self.score(texts)
        return score > threshold
