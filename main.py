import pandas as pd
import numpy as np
import os
import joblib
import warnings
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc

warnings.filterwarnings('ignore')

def preprocess_and_train(file_path, target_col, prefix, system_name):
    print("\n" + "="*50)
    print(f"ÇALIŞAN SİSTEM: {system_name}")
    print("="*50)
    
    # --- 1. VERİ YÜKLEME VE TEMİZLEME ---
    print(f"\n[Adım 1] {file_path} verisi yükleniyor...")
    df = pd.read_csv(file_path)
    
    drop_cols = ["id", "dataset", "ca", "thal", "slope"]
    df = df.drop([col for col in drop_cols if col in df.columns], axis=1)
    df = df.dropna()
    
    df[target_col] = df[target_col].apply(lambda x: 1 if x > 0 else 0)
    
    # Kategorik veriler One-Hot Encoding
    df = pd.get_dummies(df, columns=["sex", "cp", "fbs", "restecg", "exang"], drop_first=True)
    df = df.astype(int, errors="ignore")
    
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=68, stratify=y)

    # SMOTE Uygulaması (Sadece Eğitim Setine)
    print("[Adım 2] Veri Dengesizliği Çözülüyor (SMOTE)...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    # Ölçekleme
    print("[Adım 3] Veriler Standardize Ediliyor...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled = scaler.transform(X_test)
    
    # Modeller ve Scaler Kaydı
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, f"models/{prefix}scaler.pkl")
    joblib.dump(feature_names, f"models/{prefix}feature_names.pkl")

    # --- 2. MODELLERİN EĞİTİLMESİ (Logistic & Random Forest) ---
    print("\n[Adım 4] Makine Öğrenmesi Modelleri Eğitiliyor...")
    modeller = {}
    
    print(" -> Logistic Regression Eğitiliyor...")
    param_lr = {'C': [0.1, 1, 10]}
    grid_lr = GridSearchCV(LogisticRegression(max_iter=1000), param_lr, cv=5, scoring="accuracy")
    grid_lr.fit(X_train_scaled, y_train_res)
    modeller['Logistic_Regression'] = grid_lr.best_estimator_
    
    print(" -> Random Forest Eğitiliyor...")
    param_rf = {'n_estimators': [50, 100], 'max_depth': [None, 5, 10]}
    grid_rf = GridSearchCV(RandomForestClassifier(random_state=42), param_rf, cv=5, scoring="accuracy")
    grid_rf.fit(X_train_scaled, y_train_res)
    modeller['Random_Forest'] = grid_rf.best_estimator_
    
    best_model_name = "Random_Forest" if grid_rf.best_score_ > grid_lr.best_score_ else "Logistic_Regression"
    print(f" -> En Başarılı Model: {best_model_name}")
    
    joblib.dump(modeller[best_model_name], f"models/{prefix}best_model.pkl")

    # --- 3. TEST VE GRAFİKLER ---
    print("\n[Adım 5] Grafikler Çiziliyor (ROC & Confusion Matrix)...")
    os.makedirs("results/images", exist_ok=True)
    
    for name, model in modeller.items():
        preds = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, preds)
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, preds)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f"{name} (Acc: {acc:.2f})")
        plt.tight_layout()
        plt.savefig(f"results/images/{prefix}{name}_cm.png")
        plt.close()
        
        # ROC Curve
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test_scaled)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, probs)
            plt.figure(figsize=(5, 4))
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {auc(fpr, tpr):.2f}')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.title(f"{name} ROC")
            plt.legend(loc="lower right")
            plt.tight_layout()
            plt.savefig(f"results/images/{prefix}{name}_roc.png")
            plt.close()
            
    print(f"✅ {system_name} Modelleri Eğitildi ve Kaydedildi!\n")

if __name__ == "__main__":
    # 1. Kalp Hastalığı Sistemi
    preprocess_and_train("data/raw/heart_disease_uci.csv", "num", "hd_", "KALP HASTALIĞI ANALİZİ")
    
    # 2. Kalp Krizi Sistemi
    preprocess_and_train("data/raw/heart_attack_dataset.csv", "output", "ha_", "KALP KRİZİ RİSK ANALİZİ")
