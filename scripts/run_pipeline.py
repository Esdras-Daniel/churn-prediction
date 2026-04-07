"""
Runs sequentially: load -> validate -> preprocess -> feature engineering
"""

import os
import sys
import time
import argparse

import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, precision_score, recall_score,
    f1_score, roc_auc_score
)

from xgboost import XGBClassifier

# Fix import path for local modules
# Allows imports from src/ directory structure
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Local modules - Core pipeline components
from src.data.load_data import load_data 
from src.data.preprocess import preprocess_data
from src.features.build_features import build_features
from src.utils.validate_data import validate_telco_data

def main(args):
    """
    Main training pipeline function taht orchestrates the complete ML workflow
    """

    # === MLFlow Setup - ESSENTIAL for experiment tracking ===
    # Configure MLFlow to use local file-based tracking (not a tracking server)
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    mlruns_path = args.mlflow_uri or f'file://{project_root}/mlruns' # Local file-based tracking
    mlflow.set_tracking_uri(mlruns_path)
    mlflow.set_experiment(args.experiment) # Creates experiment if doesn't exist

    # Start MLflow run - all subsequent logging will be tracked under this run
    with mlflow.start_run():
        # === Log hyperparameters and configuration ===
        # REQUIRED: These parameters are essencial for model reproducibility
        mlflow.log_param('model', 'xgboost')                # Model type for comparison
        mlflow.log_param('threshold', args.threshold)       # Classification threshold (default: 0.35)
        mlflow.log_param('test_size', args.test_size)       # Train/test split ratio

        # === STAGE 1: Data Loading & Validation
        print("🔄 Loading data...")
        df = load_data(args.input)  # Load raw CSV data with error handling
        print(f"✅ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

        # Data Quality Validation
        print("🔍 Validating data quality with Great Expectations...")
        is_valid, failed = validate_telco_data(df)
        mlflow.log_metric("data_quality_pass", int(is_valid))  # Track data quality over time

        if not is_valid:
            # Log validation failures for debugging
            import json
            mlflow.log_text(json.dumps(failed, indent=2), artifact_file='failed_expectations.json')
            raise ValueError(f'❌ Data quality check failed. Issues: {failed}')
        else:
            print('✅ Data validation passed. Logged to MLflow.')
        
        # === STAGE 2: Data Preprocessing ===
        print('🔧 Preprocessing data...')
        df = preprocess_data(df)

        # Save processed dataset for reproducibility and debugging
        processed_path = os.path.join(project_root, 'data', 'processed', 'telco_churn_processed.csv')
        os.makedirs(os.path.dirname(processed_path), exist_ok=True)
        df.to_csv(processed_path, index=False)
        print(f"✅ Processed dataset saved to {processed_path} | Shape: {df.shape}")

        # === STAGE 3: Feature Engineering ===
        print("🛠️  Building features...")
        target = args.target
        if target not in df.columns:
            raise ValueError(f'Target column "{target}" not found in data')

        # Apply feature engineering transformations
        df_enc = build_features(df, target_col=target) # Binary encoding + one-hot encoding

        # IMPORTANT: COnvert boolean columns to integers for XGBoost compatibility
        for c in df_enc.select_dtypes(include=['bool']).columns:
            df_enc[c] = df_enc[c].astype(int)
        print(f"✅ Feature engineering completed: {df_enc.shape[1]} features")

        # === CRITICAL: Save Feature Metadata for Serving Consistency ===
        # This ensures serving pipeline uses exact same features in exact same order
        import json, joblib
        artifacts_dir = os.path.join(project_root, "artifacts")
        os.makedirs(artifacts_dir, exist_ok=True)

        # Get feature columns (exclude target)
        feature_cols = list(df_enc.drop(columns=[target]).columns)

        # Save locally for development serving
        with open(os.path.join(artifacts_dir, 'feature_columns.json'), 'w') as f:
            json.dump(feature_cols, f)

        # Log to MLFlow for production serving
        mlflow.log_text('\n'.join(feature_cols), artifact_file='feature_columns.txt')

        # ESSENTIAL: Save preprocessing artifacts for serving pipeline
        # These artifacts ensure training and serving use identical transformations
        preprocessing_artifact = {
            'feature_columns': feature_cols,    # Exact feature order
            'target': target                    # Target column name
        }

        joblib.dump(preprocessing_artifact, os.path.join(artifacts_dir, 'preprocessing.pkl'))
        mlflow.log_artifact(os.path.join(artifacts_dir, 'preprocessing.pkl'))
        print(f"✅ Saved {len(feature_cols)} feature columns for serving consistency")

        # === STAGE 4: Train/Test Split ===
        print("📊 Splitting data...")
        X = df_enc.drop(columns=[target])
        y = df_enc[target]

        # Stratified split to maintain class distribution in both sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=args.test_size,
            stratify=y,
            random_state=42
        )
        print(f"✅ Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

        # === CRITICAL: Handle Class Imbalance ===
        # Calculate scale_pos_weight to handle imbalanced dataset
        # This tells XGBoost to give more weight to the minority class (churners)
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        print(f"📈 Class imbalance ratio: {scale_pos_weight:.2f} (applied to positive class)")

        # === STAGE 5: Model Training with Optimized Hyperparameters