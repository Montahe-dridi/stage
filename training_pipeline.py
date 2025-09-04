# ML/pipelines/training_pipeline.py

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import json
from datetime import datetime
from sklearn.model_selection import train_test_split
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


from ML.config.model_config import ModelConfig
from ML.features.engineering import FeatureEngineer
from ML.features.selection import FeatureSelector
from ML.models.regression.advanced_regression import AdvancedRegressionModel
from ML.models.classification.advanced_classification import AdvancedClassificationModel
from ML.evaluation.metrics import ModelEvaluator
from ML.models.ensemble.model_ensemble import ModelEnsemble


class MLTrainingPipeline:
    """Comprehensive ML training pipeline"""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.results = {}
        self.trained_models = {}

    def run_regression_pipeline(
        self, df: pd.DataFrame, target_col: str,
        algorithms: List[str] = None,
        enable_tuning: bool = True
    ) -> Dict[str, Any]:
        """Run comprehensive regression pipeline with optional hyperparameter tuning"""

        if algorithms is None:
            algorithms = ['random_forest', 'gradient_boost', 'xgboost', 'ridge']

        print(f"🚀 Starting regression pipeline for {target_col}")

        # Feature engineering
        feature_engineer = FeatureEngineer()
        df_engineered = feature_engineer.engineer_shipment_features(df)

        # Prepare features and target
        y = df_engineered[target_col].dropna()
        X = df_engineered.loc[y.index]

        # Feature selection
        X_selected, selected_features = feature_engineer.select_features(
            X.select_dtypes(include=[np.number]), y, task_type='regression'
        )

        print(f"📊 Selected {len(selected_features)} features: {selected_features[:5]}...")

        model_results = {}
        evaluator = ModelEvaluator(self.config)

        for algorithm in algorithms:
            print(f"🤖 Training {algorithm}...")

            try:
                model = AdvancedRegressionModel(algorithm, self.config)

                # Train/test split
                X_train, X_test, y_train, y_test = train_test_split(
                    X_selected, y, test_size=self.config.TEST_SIZE,
                    random_state=self.config.RANDOM_STATE
                )

                if enable_tuning:
                    # Hyperparameter tuning
                    tuning_results = model.tune_hyperparameters(X_train, y_train, search_type='random')
                else:
                    # Simple fit without tuning
                    model.fit(X_train, y_train)
                    tuning_results = None

                # Predictions
                y_pred = model.predict(X_test)

                # Evaluation
                eval_results = evaluator.evaluate_regression(y_test, y_pred, algorithm)

                # Feature importance
                try:
                    feature_importance = model.get_feature_importance()
                except:
                    feature_importance = pd.DataFrame()

                model_results[algorithm] = {
                    'evaluation': eval_results,
                    'tuning': tuning_results,
                    'feature_importance': feature_importance,
                    'model_object': model
                }

                # Save model
                model_path = model.save_model()
                print(f"💾 Model saved: {model_path}")

            except Exception as e:
                print(f"❌ Error training {algorithm}: {e}")
                continue

        # Pick best model
        best_model = min(model_results.items(),
                         key=lambda x: x[1]['evaluation']['rmse'])[0]

        print(f"🏆 Best model: {best_model}")

        self.results[f"{target_col}_regression"] = {
            'best_model': best_model,
            'all_results': model_results,
            'selected_features': selected_features,
            'target_column': target_col
        }

        return model_results

    def run_classification_pipeline(
        self, df: pd.DataFrame, target_col: str,
        algorithms: List[str] = None
    ) -> Dict[str, Any]:
        """Run comprehensive classification pipeline"""

        if algorithms is None:
            algorithms = ['random_forest', 'gradient_boost', 'xgboost', 'logistic']

        print(f"🚀 Starting classification pipeline for {target_col}")

        # Feature engineering
        feature_engineer = FeatureEngineer()
        if 'ShipmentDate' in df.columns:
            df_engineered = feature_engineer.engineer_shipment_features(df)
        else:
            df_engineered = feature_engineer.engineer_invoice_features(df)

        # Prepare features and target
        y = df_engineered[target_col].dropna()
        X = df_engineered.loc[y.index]

        # Ensure binary classification
        if target_col == 'OnTimeDeliveryFlag':
            y = (pd.to_numeric(y, errors='coerce') >= 0.5).astype(int)
        elif target_col == 'PaymentStatus':
            y = pd.factorize(y)[0]

        # Feature selection
        X_selected, selected_features = feature_engineer.select_features(
            X.select_dtypes(include=[np.number]), y, task_type='classification'
        )

        # Train multiple models
        model_results = {}
        evaluator = ModelEvaluator(self.config)

        for algorithm in algorithms:
            print(f"🤖 Training {algorithm}...")

            try:
                model = AdvancedClassificationModel(algorithm, self.config)

                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    X_selected, y, test_size=self.config.TEST_SIZE,
                    random_state=self.config.RANDOM_STATE, stratify=y
                )

                # Train model
                cv_results = model.fit(X_train, y_train)

                # Predictions
                y_pred = model.predict(X_test)
                y_pred_proba = None
                try:
                    y_pred_proba = model.predict_proba(X_test)
                except:
                    pass

                # Evaluation
                eval_results = evaluator.evaluate_classification(
                    y_test, y_pred, y_pred_proba, algorithm
                )

                model_results[algorithm] = {
                    'evaluation': eval_results,
                    'cv_results': cv_results,
                    'model_object': model
                }

                model.save_model()

            except Exception as e:
                print(f"❌ Error training {algorithm}: {e}")
                continue

        # Find best model
        best_model = max(model_results.items(),
                         key=lambda x: x[1]['evaluation']['accuracy'])[0]

        print(f"🏆 Best model: {best_model}")

        self.results[f"{target_col}_classification"] = {
            'best_model': best_model,
            'all_results': model_results,
            'selected_features': selected_features,
            'target_column': target_col
        }

        return model_results
