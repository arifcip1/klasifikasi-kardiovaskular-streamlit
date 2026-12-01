import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

# 1. BACA & BERSIHKAN DATA
df = pd.read_csv('cardio_train.csv', sep=';')
df['age_years'] = df['age'] / 365.25  # Ubah usia dari hari ke tahun

# Saring hanya data medis yang masuk akal
df = df.query("60 <= ap_hi <= 240 and 40 <= ap_lo <= 180 and ap_hi > ap_lo and 100 <= height <= 220 and weight >= 30")

FITUR = ['gender', 'height', 'weight', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'age_years']
X = df[FITUR]
y = df['cardio']
print(f"Data siap: {len(df)} baris.")

# 2. BAGI DATA LATIH (80%) & DATA UJI (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 3. BANGUN PIPELINE MODEL
stump = DecisionTreeClassifier(max_depth=1, random_state=42)
model = Pipeline([
    ('scaler', StandardScaler()),
    ('smote', SMOTE(random_state=42)),
    ('adaboost', AdaBoostClassifier(estimator=stump, n_estimators=50, random_state=42))
])

# 4. VALIDASI SILANG (4-FOLD CV) & LATIH MODEL FINAL
cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
skor_cv = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy').mean()
print(f"Rata-rata Akurasi 4-Fold CV: {skor_cv * 100:.2f}%")

model.fit(X_train, y_train)

# 5. EVALUASI PADA DATA UJI & SIMPAN MODEL
y_pred = model.predict(X_test)
print(f"Accuracy : {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(f"Precision: {precision_score(y_test, y_pred) * 100:.2f}%")
print(f"Recall   : {recall_score(y_test, y_pred) * 100:.2f}%")
print(f"F1-Score : {f1_score(y_test, y_pred) * 100:.2f}%")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

joblib.dump(model, 'adaboost_cardio_model.pkl')
print("Model berhasil disimpan!")