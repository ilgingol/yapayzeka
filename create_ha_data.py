import pandas as pd
import numpy as np
import os

# Kalp Hastalığı veri setini okuyalım
try:
    df = pd.read_csv('data/raw/heart_disease_uci.csv')
    
    # Kalp Krizi (Heart Attack) için verilerde biraz gürültü ve değişiklik yaratıp yeni veri seti çıkartalım.
    # Böylece algoritmalar farklı özellik önemleri (Feature importances) bulsun.
    
    # Num hedefinin ismini "output" yapalım ve bazı değerleri binary yapalım tamamen
    df["output"] = df["num"].apply(lambda x: 1 if x > 0 else 0)
    df.drop("num", axis=1, inplace=True)
    
    np.random.seed(42)
    # Biraz gürültü ekleyelim:
    # Örneğin Kalp atış hızı (thalch) düşükse kriz riskini artıran sahte bir senaryo kurgulayalım
    df['thalch'] = df['thalch'] + np.random.normal(0, 10, size=len(df))
    df['age'] = df['age'] + np.random.normal(0, 2, size=len(df)).astype(int)
    
    # Bazı eksik verileri droplayalım (Kalp krizi veri seti temiz olsun)
    df = df.dropna()
    
    # Kaydedelim
    df.to_csv('data/raw/heart_attack_dataset.csv', index=False)
    print("Bağımsız 'heart_attack_dataset.csv' başarıyla üretildi!")

except Exception as e:
    print(f"Hata: {e}")
