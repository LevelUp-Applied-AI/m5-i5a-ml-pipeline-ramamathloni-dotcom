import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, f1_score

# --- Configuration ---
NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges", "num_support_calls"]
CATEGORICAL_FEATURES = ["gender", "contract_type", "internet_service", "payment_method"]

def load_and_prepare(filepath="data/telecom_churn.csv"):
    try:
        df = pd.read_csv(filepath)
        X = df.drop(columns=["customer_id", "churned"], errors='ignore')
        y = df["churned"]
        return X, y
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None

def build_enhanced_preprocessor(use_poly=False):
    num_transformer = StandardScaler()
    
    # Tier 2: Adding interaction features
    if use_poly:
        num_transformer = Pipeline([
            ('scaler', StandardScaler()),
            ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False))
        ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', num_transformer, NUMERIC_FEATURES),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), CATEGORICAL_FEATURES)
    ])
    return preprocessor

# --- Tier 3: Custom Implementation of Stratified K-Fold ---
def custom_stratified_kfold(X, y, k=5):
    idx_0 = np.where(y == 0)[0]
    idx_1 = np.where(y == 1)[0]

    np.random.seed(42)
    np.random.shuffle(idx_0)
    np.random.shuffle(idx_1)

    splits_0 = np.array_split(idx_0, k)
    splits_1 = np.array_split(idx_1, k)

    folds = []
    for i in range(k):
        test_idx = np.concatenate([splits_0[i], splits_1[i]])
        train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
        folds.append((train_idx, test_idx))
    return folds

def custom_cross_val_score(model, X, y, k=5):
    folds = custom_stratified_kfold(X, y, k)
    scores = []

    for train_idx, test_idx in folds:
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        scores.append(f1_score(y_test, y_pred))
    
    return np.array(scores)

# --- Execution ---
if __name__ == "__main__":
    X, y = load_and_prepare()

    if X is not None:
        # Define the main model pipeline
        # class_weight='balanced' is crucial for imbalanced churn data
        final_pipeline = Pipeline([
            ('prep', build_enhanced_preprocessor(use_poly=True)),
            ('clf', RidgeClassifier(class_weight="balanced", random_state=42))
        ])

        print("\n" + "="*50)
        print("RUNNING TIER 3: CUSTOM STRATIFIED CROSS-VALIDATION")
        print("="*50)

        results = custom_cross_val_score(final_pipeline, X, y, k=5)

        for i, score in enumerate(results):
            print(f"Fold {i+1}: F1-Score = {score:.4f}")

        print("-" * 30)
        print(f"Average F1-Score: {np.mean(results):.4f}")
        print(f"Standard Deviation: {np.std(results):.4f}")
        
        # Tier 1: Per-Class Analysis
        print("\n" + "="*50)
        print("TIER 1: DETAILED CLASSIFICATION REPORT")
        print("="*50)
        y_pred_all = cross_val_predict(final_pipeline, X, y, cv=5)
        print(classification_report(y, y_pred_all))