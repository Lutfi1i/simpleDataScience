# =========================================
# Analisis Faktor Kelulusan Mahasiswa
# Visualisasi Ramah Presentasi
# =========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# =====================
# 1. Load Dataset
# =====================
data = pd.read_csv("data_mahasiswa.csv", sep=";")

print("=== DATA AWAL ===")
print(data.head())

print("\n=== INFO DATA ===")
print(data.info())

print("\n=== STATISTIK DATA ===")
print(data.describe())

# =====================
# 2. VISUALISASI (AMAN UNTUK AUDIENS)
# =====================

# --------- VISUAL 1: Rata-rata Nilai per Kelulusan ---------
rata_nilai = data.groupby("lulus")["nilai"].mean()

plt.figure()
plt.bar(
    ["Tidak Lulus", "Lulus"],
    rata_nilai
)
plt.xlabel("Status Kelulusan")
plt.ylabel("Rata-rata Nilai")
plt.title("Perbandingan Rata-rata Nilai Mahasiswa")
plt.show()

# --------- VISUAL 2: Boxplot Nilai ---------
plt.figure()
data.boxplot(column="nilai", by="lulus")
plt.xlabel("Kelulusan (0 = Tidak Lulus, 1 = Lulus)")
plt.ylabel("Nilai")
plt.title("Distribusi Nilai Berdasarkan Kelulusan")
plt.suptitle("")  # menghilangkan judul default pandas
plt.show()

# --------- VISUAL 3: Jumlah Mahasiswa ---------
jumlah = data["lulus"].value_counts()

plt.figure()
plt.bar(["Lulus", "Tidak Lulus"], jumlah)
plt.xlabel("Status Kelulusan")
plt.ylabel("Jumlah Mahasiswa")
plt.title("Jumlah Mahasiswa Berdasarkan Kelulusan")
plt.show()

# =====================
# 3. MACHINE LEARNING
# =====================
X = data[["nilai", "kehadiran", "jam_belajar"]]
y = data["lulus"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

# =====================
# 4. EVALUASI MODEL
# =====================
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n=== HASIL MODEL ===")
print("Akurasi Model:", accuracy)

# =====================
# 5. CONTOH PREDIKSI
# =====================
contoh_mahasiswa = np.array([[75, 85, 10]])  # nilai, kehadiran, jam belajar
hasil = model.predict(contoh_mahasiswa)

print("\n=== PREDIKSI MAHASISWA BARU ===")
if hasil[0] == 1:
    print("Mahasiswa diprediksi: LULUS")
else:
    print("Mahasiswa diprediksi: TIDAK LULUS")
