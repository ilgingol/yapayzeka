import nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell
import os

os.makedirs('notebooks', exist_ok=True)

nb = new_notebook()

nb.cells.extend([
    new_markdown_cell('# 🔍 Kalp Hastalığı Veri Seti - Exploratory Data Analysis (EDA)\nBu notebook yapay zeka modellerini eğitmeden önce veriyi anlamak, dağılımları görmek ve eksik verileri analiz etmek için hazırlanmıştır.'),
    new_code_cell('import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nimport warnings\nwarnings.filterwarnings("ignore")'),
    new_markdown_cell('## 1. Veriyi Yükleme'),
    new_code_cell('df = pd.read_csv("../data/raw/heart_disease_uci.csv")\ndf.head()'),
    new_markdown_cell('## 2. Genel İstatistikler ve Veri Yapısı'),
    new_code_cell('df.info()'),
    new_code_cell('df.describe()'),
    new_markdown_cell('## 3. Eksik Verilerin Analizi'),
    new_code_cell('plt.figure(figsize=(10,6))\nsns.heatmap(df.isnull(), cbar=False, cmap="viridis")\nplt.title("Eksik Veri Isı Haritası")\nplt.show()'),
    new_markdown_cell('## 4. Hedef Değişkenin Dağılımı (Kalp Hastalığı Oranı)'),
    new_code_cell('df["target"] = df["num"].apply(lambda x: 1 if x > 0 else 0)\nplt.figure(figsize=(6,4))\nsns.countplot(data=df, x="target", palette="Set2")\nplt.title("Kalp Hastalığı Dağılımı (0 = Sağlıklı, 1 = Hasta)")\nplt.show()'),
    new_markdown_cell('## 5. Korelasyon Matrisi'),
    new_code_cell('plt.figure(figsize=(12,8))\n# Sadece sayısal sütunları seçerek korelasyon haritası çizdirme\nnumeric_columns = df.select_dtypes(include=[np.number])\ncorr_matrix = numeric_columns.corr()\nsns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")\nplt.title("Özellik Korelasyon Haritası")\nplt.show()'),
])

with open("notebooks/01_EDA.ipynb", "w", encoding="utf-8") as f:
    nbformat.write(nb, f)
