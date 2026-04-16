import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate, train_test_split, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score

# --- Task 1 & 2: Setup remains the same ---
NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges", "num_support_calls"]
CATEGORICAL_FEATURES = ["gender", "contract_type", "internet_service", "payment_method"]

def load_and_prepare(filepath="data/telecom_churn.csv"):
    try:
        df = pd.read_csv(filepath)
        X = df.drop(columns=["customer_id", "churned"], errors='ignore')
        y = df["churned"]
        return X, y
    except:
        return None

# --- Tier 2 Extension: Pipeline Factory with Feature Engineering ---
def build_enhanced_preprocessor(use_poly=False):
    """
    Creates a preprocessor. If use_poly is True, it adds interaction features 
    (e.g., tenure * monthly_charges) which is part of Tier 2 Challenge.
    """
    # Standard scaling for numbers
    num_transformer = StandardScaler()
    
    # If Tier 2 is enabled, we create interactions between numeric features
    if use_poly:
        num_transformer = Pipeline([
            ('scaler', StandardScaler()),
            ('interactions', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False))
        ])

    return ColumnTransformer(transformers=[
        ('num', num_transformer, NUMERIC_FEATURES),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), CATEGORICAL_FEATURES)
    ])

def define_models(use_poly=False):
    preprocessor = build_enhanced_preprocessor(use_poly=use_poly)
    # Configurations from Task 3
    base_models = {
        "LogReg_default": LogisticRegression(C=1.0, random_state=42, max_iter=1000, class_weight="balanced"),
        "RidgeClassifier": RidgeClassifier(alpha=1.0, random_state=42, class_weight="balanced"),
        "Dummy_most_frequent": DummyClassifier(strategy='most_frequent')
    }
    return {name: Pipeline([('prep', preprocessor), ('clf', model)]) for name, model in base_models.items()}

# --- Tier 1 Extension: Per-Class Analysis ---
def run_per_class_analysis(models, X, y):
    """
    Tier 1 Challenge: Generates a full classification report using cross_val_predict.
    """
    print("\n" + "="*50)
    print("TIER 1: PER-CLASS ANALYSIS (Minority Class Performance)")
    print("="*50)
    for name, pipeline in models.items():
        # Get predictions using cross-validation
        y_pred = cross_val_predict(pipeline, X, y, cv=5)
        print(f"\nModel: {name}")
        print(classification_report(y, y_pred))

if __name__ == "__main__":
    X, y = load_and_prepare()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 1. Run Analysis WITHOUT Feature Engineering
    print("Running Baseline Models...")
    models_baseline = define_models(use_poly=False)
    run_per_class_analysis(models_baseline, X_train, y_train)

    # 2. Run Analysis WITH Feature Engineering (Tier 2)
    print("\nRunning Models with Polynomial Interactions (Tier 2)...")
    models_enhanced = define_models(use_poly=True)
    run_per_class_analysis(models_enhanced, X_train, y_train)