"""
Model Training Module
Comprehensive model training with MLflow integration
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import mlflow.pytorch
import mlflow.xgboost
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any, Tuple, List
import logging
from datetime import datetime
import joblib
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainingPipeline:
    """Model training pipeline with MLflow integration"""
    
    def __init__(self, mlflow_tracking_uri: str = "http://mlflow:5000"):
        self.mlflow_tracking_uri = mlflow_tracking_uri
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        self.models = {}
        self.best_model = None
        self.best_score = 0
    
    def train_multiple_models(self, X: pd.DataFrame, y: pd.Series, 
                            experiment_name: str = "model_training") -> Dict[str, Any]:
        """Train multiple models and compare performance"""
        mlflow.set_experiment(experiment_name)
        
        with mlflow.start_run(run_name=f"model_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            logger.info("Starting multi-model training pipeline")
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Log data split info
            mlflow.log_param("train_size", len(X_train))
            mlflow.log_param("test_size", len(X_test))
            mlflow.log_param("n_features", X_train.shape[1])
            
            # Define models to train
            models_config = {
                'random_forest': {
                    'model': RandomForestClassifier(random_state=42),
                    'params': {
                        'n_estimators': [50, 100, 200],
                        'max_depth': [5, 10, None],
                        'min_samples_split': [2, 5]
                    }
                },
                'gradient_boosting': {
                    'model': GradientBoostingClassifier(random_state=42),
                    'params': {
                        'n_estimators': [50, 100],
                        'learning_rate': [0.01, 0.1, 0.2],
                        'max_depth': [3, 5]
                    }
                },
                'logistic_regression': {
                    'model': LogisticRegression(random_state=42, max_iter=1000),
                    'params': {
                        'C': [0.1, 1, 10],
                        'penalty': ['l1', 'l2'],
                        'solver': ['liblinear']
                    }
                },
                'xgboost': {
                    'model': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
                    'params': {
                        'n_estimators': [50, 100],
                        'learning_rate': [0.01, 0.1],
                        'max_depth': [3, 6]
                    }
                }
            }
            
            results = {}
            
            # Train each model
            for model_name, config in models_config.items():
                logger.info(f"Training {model_name}")
                
                with mlflow.start_run(run_name=f"{model_name}_training", nested=True):
                    result = self._train_single_model(
                        config['model'], config['params'],
                        X_train, X_test, y_train, y_test,
                        model_name
                    )
                    results[model_name] = result
            
            # Train neural network
            logger.info("Training neural network")
            with mlflow.start_run(run_name="neural_network_training", nested=True):
                nn_result = self._train_neural_network(
                    X_train, X_test, y_train, y_test
                )
                results['neural_network'] = nn_result
            
            # Find best model
            best_model_name = max(results.keys(), key=lambda k: results[k]['test_accuracy'])
            self.best_model = results[best_model_name]['model']
            self.best_score = results[best_model_name]['test_accuracy']
            
            # Log best model info
            mlflow.log_param("best_model", best_model_name)
            mlflow.log_metric("best_accuracy", self.best_score)
            
            # Log comparison results
            comparison_data = {
                name: {
                    'accuracy': result['test_accuracy'],
                    'f1_score': result['test_f1'],
                    'roc_auc': result['test_roc_auc']
                }
                for name, result in results.items()
            }
            
            comparison_path = '/tmp/model_comparison.json'
            with open(comparison_path, 'w') as f:
                json.dump(comparison_data, f, indent=2)
            mlflow.log_artifact(comparison_path, "model_comparison")
            
            logger.info(f"Model training completed. Best model: {best_model_name} (Accuracy: {self.best_score:.4f})")
            return results
    
    def _train_single_model(self, model, param_grid: Dict, X_train: pd.DataFrame, 
                          X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series,
                          model_name: str) -> Dict[str, Any]:
        """Train a single model with hyperparameter tuning"""
        
        # Hyperparameter tuning
        grid_search = GridSearchCV(
            model, param_grid, cv=5, scoring='accuracy', n_jobs=-1
        )
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        
        # Log hyperparameters
        for param, value in grid_search.best_params_.items():
            mlflow.log_param(param, value)
        
        # Cross-validation scores
        cv_scores = cross_val_score(best_model, X_train, y_train, cv=5)
        mlflow.log_metric("cv_mean_accuracy", cv_scores.mean())
        mlflow.log_metric("cv_std_accuracy", cv_scores.std())
        
        # Train on full training set
        best_model.fit(X_train, y_train)
        
        # Predictions
        y_train_pred = best_model.predict(X_train)
        y_test_pred = best_model.predict(X_test)
        
        # Calculate metrics
        train_metrics = self._calculate_metrics(y_train, y_train_pred, best_model, X_train)
        test_metrics = self._calculate_metrics(y_test, y_test_pred, best_model, X_test)
        
        # Log metrics
        for metric, value in train_metrics.items():
            mlflow.log_metric(f"train_{metric}", value)
        
        for metric, value in test_metrics.items():
            mlflow.log_metric(f"test_{metric}", value)
        
        # Save model
        if model_name == 'xgboost':
            mlflow.xgboost.log_model(best_model, "model")
        else:
            mlflow.sklearn.log_model(best_model, "model")
        
        # Feature importance (if available)
        if hasattr(best_model, 'feature_importances_'):
            feature_importance = dict(zip(X_train.columns, best_model.feature_importances_))
            
            # Log top 10 most important features
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            for i, (feature, importance) in enumerate(sorted_features[:10]):
                mlflow.log_metric(f"feature_importance_{i+1}_{feature}", importance)
        
        return {
            'model': best_model,
            'train_accuracy': train_metrics['accuracy'],
            'test_accuracy': test_metrics['accuracy'],
            'test_f1': test_metrics['f1_score'],
            'test_roc_auc': test_metrics['roc_auc'],
            'best_params': grid_search.best_params_
        }
    
    def _train_neural_network(self, X_train: pd.DataFrame, X_test: pd.DataFrame,
                            y_train: pd.Series, y_test: pd.Series) -> Dict[str, Any]:
        """Train a neural network model"""
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train.values)
        X_test_tensor = torch.FloatTensor(X_test.values)
        y_train_tensor = torch.FloatTensor(y_train.values)
        y_test_tensor = torch.FloatTensor(y_test.values)
        
        # Define neural network
        class NeuralNetwork(nn.Module):
            def __init__(self, input_size):
                super().__init__()
                self.layers = nn.Sequential(
                    nn.Linear(input_size, 128),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(64, 32),
                    nn.ReLU(),
                    nn.Linear(32, 1),
                    nn.Sigmoid()
                )
            
            def forward(self, x):
                return self.layers(x)
        
        # Initialize model
        input_size = X_train.shape[1]
        model = NeuralNetwork(input_size)
        criterion = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Training parameters
        epochs = 100
        batch_size = 32
        
        # Log hyperparameters
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("learning_rate", 0.001)
        mlflow.log_param("architecture", "128-64-32-1")
        
        # Training loop
        model.train()
        for epoch in range(epochs):
            total_loss = 0
            n_batches = len(X_train_tensor) // batch_size
            
            for i in range(0, len(X_train_tensor), batch_size):
                batch_X = X_train_tensor[i:i+batch_size]
                batch_y = y_train_tensor[i:i+batch_size].unsqueeze(1)
                
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / n_batches
            if epoch % 20 == 0:
                mlflow.log_metric("train_loss", avg_loss, step=epoch)
        
        # Evaluation
        model.eval()
        with torch.no_grad():
            train_outputs = model(X_train_tensor)
            test_outputs = model(X_test_tensor)
            
            train_predictions = (train_outputs > 0.5).float().squeeze()
            test_predictions = (test_outputs > 0.5).float().squeeze()
        
        # Calculate metrics
        train_accuracy = (train_predictions == y_train_tensor).float().mean().item()
        test_accuracy = (test_predictions == y_test_tensor).float().mean().item()
        
        # Convert to numpy for sklearn metrics
        y_test_np = y_test.values
        test_pred_np = test_predictions.numpy()
        test_prob_np = test_outputs.squeeze().numpy()
        
        test_f1 = f1_score(y_test_np, test_pred_np)
        test_roc_auc = roc_auc_score(y_test_np, test_prob_np)
        
        # Log metrics
        mlflow.log_metric("train_accuracy", train_accuracy)
        mlflow.log_metric("test_accuracy", test_accuracy)
        mlflow.log_metric("test_f1_score", test_f1)
        mlflow.log_metric("test_roc_auc", test_roc_auc)
        
        # Save model
        mlflow.pytorch.log_model(model, "model")
        
        return {
            'model': model,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'test_f1': test_f1,
            'test_roc_auc': test_roc_auc,
            'best_params': {'epochs': epochs, 'batch_size': batch_size, 'lr': 0.001}
        }
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray, 
                         model, X: pd.DataFrame) -> Dict[str, float]:
        """Calculate comprehensive metrics"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1_score': f1_score(y_true, y_pred, average='weighted')
        }
        
        # ROC AUC (if model has predict_proba)
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X)[:, 1]
            metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
        else:
            metrics['roc_auc'] = 0.5  # Random baseline
        
        return metrics
    
    def train_ensemble_model(self, X: pd.DataFrame, y: pd.Series,
                           experiment_name: str = "ensemble_training") -> Dict[str, Any]:
        """Train an ensemble model combining multiple base models"""
        mlflow.set_experiment(experiment_name)
        
        with mlflow.start_run(run_name=f"ensemble_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            logger.info("Training ensemble model")
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Base models
            base_models = {
                'rf': RandomForestClassifier(n_estimators=100, random_state=42),
                'gb': GradientBoostingClassifier(n_estimators=100, random_state=42),
                'xgb': xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
            }
            
            # Train base models and collect predictions
            base_predictions_train = np.zeros((len(X_train), len(base_models)))
            base_predictions_test = np.zeros((len(X_test), len(base_models)))
            
            for i, (name, model) in enumerate(base_models.items()):
                logger.info(f"Training base model: {name}")
                model.fit(X_train, y_train)
                
                base_predictions_train[:, i] = model.predict_proba(X_train)[:, 1]
                base_predictions_test[:, i] = model.predict_proba(X_test)[:, 1]
            
            # Meta-learner
            meta_model = LogisticRegression(random_state=42)
            meta_model.fit(base_predictions_train, y_train)
            
            # Final predictions
            final_predictions = meta_model.predict(base_predictions_test)
            final_probabilities = meta_model.predict_proba(base_predictions_test)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, final_predictions)
            f1 = f1_score(y_test, final_predictions)
            roc_auc = roc_auc_score(y_test, final_probabilities)
            
            # Log metrics
            mlflow.log_metric("ensemble_accuracy", accuracy)
            mlflow.log_metric("ensemble_f1_score", f1)
            mlflow.log_metric("ensemble_roc_auc", roc_auc)
            
            # Log base model weights
            for i, name in enumerate(base_models.keys()):
                mlflow.log_param(f"base_model_{i}", name)
                mlflow.log_metric(f"meta_weight_{name}", meta_model.coef_[0][i])
            
            # Save ensemble components
            ensemble_path = '/tmp/ensemble_models.joblib'
            ensemble_data = {
                'base_models': base_models,
                'meta_model': meta_model
            }
            joblib.dump(ensemble_data, ensemble_path)
            mlflow.log_artifact(ensemble_path, "ensemble_model")
            
            logger.info(f"Ensemble training completed. Accuracy: {accuracy:.4f}")
            
            return {
                'base_models': base_models,
                'meta_model': meta_model,
                'accuracy': accuracy,
                'f1_score': f1,
                'roc_auc': roc_auc
            }

def main():
    """Example usage of model training pipeline"""
    # Create sample data
    np.random.seed(42)
    n_samples = 1000
    n_features = 20
    
    X = np.random.randn(n_samples, n_features)
    y = (X[:, 0] + X[:, 1] + np.random.randn(n_samples) * 0.1 > 0).astype(int)
    
    # Convert to DataFrame
    feature_names = [f'feature_{i}' for i in range(n_features)]
    X_df = pd.DataFrame(X, columns=feature_names)
    y_series = pd.Series(y, name='target')
    
    # Train models
    pipeline = ModelTrainingPipeline()
    results = pipeline.train_multiple_models(X_df, y_series)
    
    print("Model training completed successfully!")
    print(f"Best model accuracy: {pipeline.best_score:.4f}")

if __name__ == "__main__":
    main()