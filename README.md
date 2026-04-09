# 🩺 Çift Kademeli (Dual-System) Kardiyovasküler Teşhis ve Raporlama Sistemi

Bu proje, hastaların test sonuçları ve klinik bulgularını (yaş, kolesterol, ekg vb.) analiz ederek **Makine Öğrenmesi (Machine Learning)** ile iki farklı tahminde bulunur:
1. Hastada uzun vadeli kalp/damar hastalığı ihtimali
2. Anlık (Akut) Kalp Krizi geçirme riski

Klasik projelerin aksine, birbirine bağlı karmaşık dosyalar yerine tamamen **yalın ve akademik formata uygun** olarak tasarlanmıştır.

## 📂 Proje Mimarisi (Dosya Yapısı)

```text
kalp_projesi/
│
├── data/
│   └── raw/
│       ├── heart_disease_uci.csv       # Ana Kalp Hastalığı Veri Seti
│       └── heart_attack_dataset.csv    # Anlık Kalp Krizi Tahmin Seti
│
├── models/                             # Eğitim sonrası en başarılı modellerin kaydedildiği dizi
│   ├── ha_best_model.pkl               # Kalp Krizi Tahmin Modeli (Rastgele Orman / Log. Reg)
│   ├── hd_best_model.pkl               # Hastalık Tahmin Modeli
│   └── ...scaler.pkl                   # Veri standardizasyon formülleri
│
├── notebooks/
│   └── 01_EDA.ipynb                    # Verileri anlamak için yapılan Keşifçi Veri Analizi Defteri
│
├── results/
│   └── images/                         # Confusion Matrix ve ROC Eğrisi Grafikleri
│
├── main.py                             # Tüm yapay zeka eğitimlerini başlatan ANA DOSYA
├── app.py                              # Web Arayüzünün kodlandığı dosya
└── requirements.txt                    # Gerekli Kütüphaneler
```

## ⚙️ Hangi Teknolojiler ve Algoritmalar Kullanıldı?
- **Python:** Veri işleme ve temel sistem dili.
- **Scikit-Learn (Sklearn):** Makine Öğrenmesi kütüphanesi.
- **Modeller:** Sadece **Logistic Regression** ve **Random Forest (Rastgele Orman)** algoritmaları kullanılmıştır. 
- **SMOTE Overage:** Veri setindeki Sınıf Dengesizliği (çok sağlıklı insan vs az hasta insan sorunu) SMOTE tekniği ile çözülmüştür.
- **Streamlit:** Tahmin sistemini hocaların ve jürinin kolayca kullanabilmesi için arayüze (Frontend) döken Framework'tür. Teması, Github standartlarından uzak olacak şekilde Glassmorphism (Şeffaflık) ve Pembe tonlarıyla özel tasarlanmıştır.
- **Jupyter Notebook:** Modelleri eğitmeden önce özelliklerin (*feature*) değerini görebilmek için (Eksik veriler, Korelasyon) keşifçi grafikler çizilmiştir.

## 🚀 Projeyi Nasıl Çalıştırabilirsiniz?

**1. Öncelikle Gerekli Python Kütüphanelerini Kurun:**
```bash
pip install -r requirements.txt
```

**2. Yapay Zekayı Eğitin (Modelleri Üretin):**
Mevcut iki veri setini (Hastalık + Kriz) eğitmek için kodların toplandığı ana dosyayı (main.py) çalıştırın:
```bash
python main.py
```
*Bu işlem sonucunda `results` klasörüne grafikleriniz ve `models` klasörüne de .pkl yapay zeka zekalarınız kayıt olacaktır.*

**3. Test Ekranını (Arayüzü) Açın:**
Eğittiğiniz modele tarayıcı üzerinden veri girerek denemek için:
```bash
streamlit run app.py
```

Sistem yukarıda belirtilen şekilde sorunsuz teslimata hazırdır. 
