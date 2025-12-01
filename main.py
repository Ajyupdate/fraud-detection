import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier # Import XGBoost

# --- 1. Load and Preprocess Data ---
print("--- 1. Data Loading and Preprocessing ---")
df = pd.read_csv("creditcard.csv")

# Ensure Time and Amount are scaled for optimal performance
scaler = StandardScaler()
df['Time'] = scaler.fit_transform(df[['Time']])
df['Amount'] = scaler.fit_transform(df[['Amount']])

# Define features and target
X = df.drop(columns=['Class'])
y = df['Class']

# Split dataset (stratified split is crucial for imbalanced data)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- 2. Apply SMOTE to Training Data ---
smote = SMOTE(sampling_strategy='minority', random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print(f"Original training fraud count: {y_train.value_counts()[1]}")
print(f"SMOTE training fraud count: {y_train_sm.value_counts()[1]}")


# --- 3. Train and Evaluate Logistic Regression (LR) ---
print("\n" + "="*50)
print("--- 3. Logistic Regression Results (Trained on SMOTE) ---")
print("="*50)

# max_iter increased for convergence, but NO class_weight is used 
# because SMOTE already balanced the data.
lr_model = LogisticRegression(max_iter=5000)
lr_model.fit(X_train_sm, y_train_sm)
lr_y_pred = lr_model.predict(X_test)

print("Classification Report:")
print(classification_report(y_test, lr_y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, lr_y_pred))


# --- 4. Train and Evaluate XGBoost Classifier (XGB) ---
print("\n" + "="*50)
print("--- 4. XGBoost Classifier Results (Trained on SMOTE) ---")
print("="*50)

# XGBoost is a powerful tree model. We rely on SMOTE for balancing.
xgb_model = XGBClassifier(
    n_estimators=100, 
    random_state=42, 
    use_label_encoder=False, 
    eval_metric='logloss',
    # We can also add scale_pos_weight here instead of SMOTE, 
    # but we stick to SMOTE for comparison consistency
)
xgb_model.fit(X_train_sm, y_train_sm)

xgb_y_pred = xgb_model.predict(X_test)

print("Classification Report:")
print(classification_report(y_test, xgb_y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, xgb_y_pred))