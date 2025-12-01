import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping

print("--- Loading and Preprocessing Data ---")
df = pd.read_csv("creditcard.csv")


# Ensure Time and Amount are scaled for optimal performance
time_scaler = StandardScaler()
amount_scaler = StandardScaler()
df['Time'] = time_scaler.fit_transform(df[['Time']])
df['Amount'] = amount_scaler.fit_transform(df[['Amount']])

X = df.drop(columns='Class')
y = df['Class']

#split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

##Scale your original training data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


#Apply SMOTE
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train_scaled, y_train)

# ---2. Define Neural Network Model---

model = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=(X_train_sm.shape[1],)),
    layers.Dropout(0.3),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['Precision', 'Recall', 'AUC']
)



early_stop = EarlyStopping(
    monitor='val_auc',
    patience=5,
    restore_best_weights=True,
    mode='max'
)

#---3. Train Model ---
print("\n--- Training Neural Network ---")
history = model.fit(
    X_train_sm, y_train_sm,
    validation_data=(X_test_scaled, y_test),
    epochs=25,
    batch_size=128,
)

#---4. Evaluate Model ---
print("\n--- Evaluating Neural Network ---")
y_pred_prob = model.predict(X_test_scaled)
y_pred = (y_pred_prob > 0.5).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))




plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.show()


print("\n--- Model Summary ---")
model.summary()
