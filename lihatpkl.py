import joblib

model = joblib.load('adaboost_cardio_model.pkl')

# Melihat struktur pipeline & parameter tiap tahap
print(model)

# Mengecek urutan fitur yang diharapkan model
print("Fitur:", model.feature_names_in_)

# Mengecek jumlah estimator (Decision Stump) di dalam AdaBoost
print("Jumlah pohon:", len(model.named_steps['adaboost'].estimators_))