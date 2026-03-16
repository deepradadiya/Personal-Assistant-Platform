"""
Model Evaluation Module
Comprehensive model evaluation with MLflow integration
"""

import pandas as pd
import numpy as np
import mlflow
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve
)
from sklearn.model_selection import learning_curve, validation_curve
import joblib
from typing import Dict, Any, List, Tuple
import logging
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelEvaluationPipeline:
    """Model evaluation pipeline with MLflow integration"""
    
    def __init__(self, mlflow_tracking_uri: str = "http://mlflow:5000"):
        self.mlflow_tracking_uri = mlflow_tracking_uri
        mlflow.set_tracking_uri(mlflow_tracking_uri)
    
    def comprehensive_evaluation(self, model, X_test: pd.DataFrame, y_test: pd.Series,
                               X_train: pd.DataFrame = None, y_train: pd.Series = None,
                               model_name: str = "model", 
                               experiment_name: str = "model_evaluation") -> Dict[str, Any]:
        """Perform comprehensive model evaluation"""
        mlflow.set_experiment(experiment_name)
        
        with mlflow.start_run(run_name=f"{model_name}_evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            logger.info(f"Starting comprehensive evaluation for {model_name}")
            
            # Basic predictions
            y_pred = model.predict(X_test)
            
            # Probability predictions (if available)
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X_test)[:, 1]
            else:
                y_prob = None
            
            # Calculate basic metrics
            metrics = self._calculate_basic_metrics(y_test, y_pred, y_prob)
            
            # Log basic metrics
            for metric_name, value in metrics.items():
                mlflow.log_metric(metric_name, value)
            
            # Generate and log visualizations
            self._generate_confusion_matrix(y_test, y_pred, model_name)
            
            if y_prob is not None:
                self._generate_roc_curve(y_test, y_prob, model_name)
                self._generate_precision_recall_curve(y_test, y_prob, model_name)
            
            # Feature importance analysis
            if hasattr(model, 'feature_importances_'):
                self._analyze_feature_importance(model, X_test.columns, model_name)
            
            # Learning curves (if training data provided)
            if X_train is not None and y_train is not None:
                self._generate_learning_curves(model, X_train, y_train, model_name)
            
            # Classification report
            report = classification_report(y_test, y_pred, output_dict=True)
            self._log_classification_report(report)
            
            # Model performance by class
            self._analyze_class_performance(y_test, y_pred, y_prob)
            
            # Error analysis
            self._perform_error_analysis(X_test, y_test, y_pred, model_name)
            
            logger.info(f"Comprehensive evaluation completed for {model_name}")
            
            return {
                'metrics': metrics,
                'classification_report': report,
                'model_name': model_name
            }
    
    def _calculate_basic_metrics(self, y_true: pd.Series, y_pred: np.ndarray, 
                               y_prob: np.ndarray = None) -> Dict[str, float]:
        """Calculate basic classification metrics"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_macro': precision_score(y_true, y_pred, average='macro'),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted'),
            'recall_macro': recall_score(y_true, y_pred, average='macro'),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted'),
            'f1_macro': f1_score(y_true, y_pred, average='macro'),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted')
        }
        
        if y_prob is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
        
        return metrics
    
    def _generate_confusion_matrix(self, y_true: pd.Series, y_pred: np.ndarray, 
                                 model_name: str):
        """Generate and log confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        cm_path = f'/tmp/confusion_matrix_{model_name}.png'
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        mlflow.log_artifact(cm_path, "evaluation_plots")
        
        # Log confusion matrix values
        mlflow.log_metric("true_negatives", int(cm[0, 0]))
        mlflow.log_metric("false_positives", int(cm[0, 1]))
        mlflow.log_metric("false_negatives", int(cm[1, 0]))
        mlflow.log_metric("true_positives", int(cm[1, 1]))
    
    def _generate_roc_curve(self, y_true: pd.Series, y_prob: np.ndarray, 
                          model_name: str):
        """Generate and log ROC curve"""
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_score = roc_auc_score(y_true, y_prob)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        roc_path = f'/tmp/roc_curve_{model_name}.png'
        plt.savefig(roc_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        mlflow.log_artifact(roc_path, "evaluation_plots")
    
    def _generate_precision_recall_curve(self, y_true: pd.Series, y_prob: np.ndarray,
                                       model_name: str):
        """Generate and log precision-recall curve"""
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, label='Precision-Recall Curve')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        pr_path = f'/tmp/precision_recall_{model_name}.png'
        plt.savefig(pr_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        mlflow.log_artifact(pr_path, "evaluation_plots")
    
    def _analyze_feature_importance(self, model, feature_names: List[str], 
                                  model_name: str):
        """Analyze and log feature importance"""
        importance = model.feature_importances_
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        # Log top features
        for i, (_, row) in enumerate(feature_importance.head(10).iterrows()):
            mlflow.log_metric(f"feature_importance_{i+1}_{row['feature']}", row['importance'])
        
        # Create feature importance plot
        plt.figure(figsize=(10, 8))
        top_features = feature_importance.head(15)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Feature Importance')
        plt.title(f'Top 15 Feature Importances - {model_name}')
        plt.gca().invert_yaxis()
        
        importance_path = f'/tmp/feature_importance_{model_name}.png'
        plt.savefig(importance_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        mlflow.log_artifact(importance_path, "evaluation_plots")
        
        # Save feature importance data
        importance_data_path = f'/tmp/feature_importance_{model_name}.csv'
        feature_importance.to_csv(importance_data_path, index=False)
        mlflow.log_artifact(importance_data_path, "evaluation_data")
    
    def _generate_learning_curves(self, model, X_train: pd.DataFrame, 
                                y_train: pd.Series, model_name: str):
        """Generate and log learning curves"""
        train_sizes, train_scores, val_scores = learning_curve(
            model, X_train, y_train, cv=5, n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 10)
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, train_mean, 'o-', label='Training Score')
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1)
        plt.plot(train_sizes, val_mean, 'o-', label='Validation Score')
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1)
        
        plt.xlabel('Training Set Size')
        plt.ylabel('Accuracy Score')
        plt.title(f'Learning Curves - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        learning_path = f'/tmp/learning_curves_{model_name}.png'
        plt.savefig(learning_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        mlflow.log_artifact(learning_path, "evaluation_plots")
        
        # Log final training and validation scores
        mlflow.log_metric("final_train_score", train_mean[-1])
        mlflow.log_metric("final_val_score", val_mean[-1])
        mlflow.log_metric("train_val_gap", train_mean[-1] - val_mean[-1])
    
    def _log_classification_report(self, report: Dict[str, Any]):
        """Log detailed classification report"""
        for class_name, metrics in report.items():
            if isinstance(metrics, dict):
                for metric_name, value in metrics.items():
                    if isinstance(value, (int, float)):
                        mlflow.log_metric(f"{class_name}_{metric_name}", value)
    
    def _analyze_class_performance(self, y_true: pd.Series, y_pred: np.ndarray,
                                 y_prob: np.ndarray = None):
        """Analyze performance by class"""
        classes = np.unique(y_true)
        
        for class_label in classes:
            # Binary classification metrics for each class
            y_true_binary = (y_true == class_label).astype(int)
            y_pred_binary = (y_pred == class_label).astype(int)
            
            precision = precision_score(y_true_binary, y_pred_binary)
            recall = recall_score(y_true_binary, y_pred_binary)
            f1 = f1_score(y_true_binary, y_pred_binary)
            
            mlflow.log_metric(f"class_{class_label}_precision", precision)
            mlflow.log_metric(f"class_{class_label}_recall", recall)
            mlflow.log_metric(f"class_{class_label}_f1", f1)
            
            # Class distribution
            class_count = np.sum(y_true == class_label)
            class_percentage = (class_count / len(y_true)) * 100
            mlflow.log_metric(f"class_{class_label}_count", class_count)
            mlflow.log_metric(f"class_{class_label}_percentage", class_percentage)
    
    def _perform_error_analysis(self, X_test: pd.DataFrame, y_true: pd.Series,
                              y_pred: np.ndarray, model_name: str):
        """Perform error analysis"""
        # Identify misclassified samples
        errors = y_true != y_pred
        error_rate = np.mean(errors)
        
        mlflow.log_metric("error_rate", error_rate)
        mlflow.log_metric("correct_predictions", np.sum(~errors))
        mlflow.log_metric("incorrect_predictions", np.sum(errors))
        
        if np.sum(errors) > 0:
            # Analyze error patterns
            error_data = X_test[errors].copy()
            error_data['true_label'] = y_true[errors]
            error_data['predicted_label'] = y_pred[errors]
            
            # Save error samples
            error_path = f'/tmp/error_analysis_{model_name}.csv'
            error_data.head(100).to_csv(error_path, index=False)  # Save first 100 errors
            mlflow.log_artifact(error_path, "evaluation_data")
            
            # Error distribution by true class
            error_by_class = {}
            for class_label in np.unique(y_true):
                class_errors = np.sum((y_true == class_label) & errors)
                class_total = np.sum(y_true == class_label)
                error_by_class[f"class_{class_label}_error_rate"] = class_errors / class_total if class_total > 0 else 0
            
            for metric, value in error_by_class.items():
                mlflow.log_metric(metric, value)
    
    def compare_models(self, models: Dict[str, Any], X_test: pd.DataFrame, 
                      y_test: pd.Series, experiment_name: str = "model_comparison") -> Dict[str, Any]:
        """Compare multiple models"""
        mlflow.set_experiment(experiment_name)
        
        with mlflow.start_run(run_name=f"model_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            logger.info("Starting model comparison")
            
            comparison_results = {}
            
            for model_name, model in models.items():
                logger.info(f"Evaluating {model_name}")
                
                # Get predictions
                y_pred = model.predict(X_test)
                
                # Calculate metrics
                metrics = self._calculate_basic_metrics(y_test, y_pred)
                comparison_results[model_name] = metrics
                
                # Log metrics with model prefix
                for metric_name, value in metrics.items():
                    mlflow.log_metric(f"{model_name}_{metric_name}", value)
            
            # Create comparison visualization
            self._create_model_comparison_plot(comparison_results)
            
            # Find best model
            best_model = max(comparison_results.keys(), 
                           key=lambda k: comparison_results[k]['accuracy'])
            best_accuracy = comparison_results[best_model]['accuracy']
            
            mlflow.log_param("best_model", best_model)
            mlflow.log_metric("best_accuracy", best_accuracy)
            
            # Save comparison results
            comparison_path = '/tmp/model_comparison_results.json'
            with open(comparison_path, 'w') as f:
                json.dump(comparison_results, f, indent=2)
            mlflow.log_artifact(comparison_path, "comparison_results")
            
            logger.info(f"Model comparison completed. Best model: {best_model}")
            
            return comparison_results
    
    def _create_model_comparison_plot(self, results: Dict[str, Dict[str, float]]):
        """Create model comparison visualization"""
        models = list(results.keys())
        metrics = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, metric in enumerate(metrics):
            values = [results[model].get(metric, 0) for model in models]
            
            axes[i].bar(models, values)
            axes[i].set_title(f'{metric.replace("_", " ").title()}')
            axes[i].set_ylabel('Score')
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for j, v in enumerate(values):
                axes[i].text(j, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        comparison_plot_path = '/tmp/model_comparison_plot.png'
        plt.savefig(comparison_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        mlflow.log_artifact(comparison_plot_path, "evaluation_plots")

def main():
    """Example usage of model evaluation pipeline"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    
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
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y_series, test_size=0.2, random_state=42
    )
    
    # Train models
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    lr_model = LogisticRegression(random_state=42)
    
    rf_model.fit(X_train, y_train)
    lr_model.fit(X_train, y_train)
    
    # Evaluate models
    evaluator = ModelEvaluationPipeline()
    
    # Individual evaluations
    rf_results = evaluator.comprehensive_evaluation(
        rf_model, X_test, y_test, X_train, y_train, "random_forest"
    )
    
    lr_results = evaluator.comprehensive_evaluation(
        lr_model, X_test, y_test, X_train, y_train, "logistic_regression"
    )
    
    # Model comparison
    models = {
        'random_forest': rf_model,
        'logistic_regression': lr_model
    }
    
    comparison_results = evaluator.compare_models(models, X_test, y_test)
    
    print("Model evaluation completed successfully!")
    print("Comparison results:", comparison_results)

if __name__ == "__main__":
    main()