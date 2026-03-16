# ML Training Platform

A comprehensive machine learning training platform built with **Airflow** for pipeline orchestration and **MLflow** for model registry and experiment tracking.

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Airflow       │    │    MLflow       │    │  Model Serving  │
│   Orchestration │◄──►│   Tracking      │◄──►│      API        │
│                 │    │   Registry      │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Training       │    │   PostgreSQL    │    │    MinIO        │
│  Modules        │    │   Database      │    │   Artifacts     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🚀 Features

### Pipeline Orchestration (Airflow)
- **Data Ingestion**: Multi-source data loading with validation
- **Feature Engineering**: Automated feature creation and transformation
- **Model Training**: Multi-algorithm training with hyperparameter tuning
- **Model Evaluation**: Comprehensive performance assessment
- **Model Registration**: Automatic model versioning and deployment

### Experiment Tracking (MLflow)
- **Experiment Management**: Organized experiment tracking
- **Model Registry**: Centralized model versioning and lifecycle management
- **Artifact Storage**: Secure model and data artifact storage
- **Model Serving**: REST API for model inference

### Training Modules
- **Data Ingestion Pipeline**: CSV, Database, API, and Streaming data sources
- **Feature Engineering**: Statistical, temporal, and interaction features
- **Model Training**: Scikit-learn, XGBoost, and PyTorch models
- **Model Evaluation**: Metrics, visualizations, and performance analysis

## 🛠️ Quick Start

### Prerequisites
- Docker and Docker Compose
- Python 3.9+
- 8GB+ RAM recommended

### 1. Setup Platform
```bash
# Clone and navigate to ml-platform directory
cd ml-platform

# Make setup script executable
chmod +x scripts/setup.sh

# Run setup (this will take 5-10 minutes)
./scripts/setup.sh
```

### 2. Access Services
After setup completes, access these URLs:

- **Airflow UI**: http://localhost:8080 (admin/admin)
- **MLflow UI**: http://localhost:5000
- **Jupyter Lab**: http://localhost:8888
- **Model Serving API**: http://localhost:8001
- **MinIO Console**: http://localhost:9001 (minioadmin/minioadmin)

### 3. Run Training Pipelines
```bash
# Make training script executable
chmod +x scripts/run_training.sh

# Run ML training pipeline
./scripts/run_training.sh ml-training

# Run recommendation training pipeline
./scripts/run_training.sh recommendation-training

# Run both pipelines
./scripts/run_training.sh both
```

## 📊 Available Pipelines

### 1. ML Training Pipeline (`ml_training_pipeline`)
Complete machine learning workflow:
- Data ingestion with synthetic data generation
- Feature engineering with statistical and interaction features
- Multi-model training (Random Forest, Gradient Boosting, Logistic Regression, XGBoost)
- Comprehensive evaluation with metrics and visualizations
- Automatic model registration for high-performing models

### 2. Recommendation Training Pipeline (`recommendation_training_pipeline`)
Deep learning recommendation system:
- User-item interaction data generation
- Feature preparation with user and item statistics
- Neural network training with embedding layers
- Model evaluation with recommendation-specific metrics
- PyTorch model registration in MLflow

## 🔧 Training Modules

### Data Ingestion (`training/data_ingestion.py`)
```python
from training.data_ingestion import DataIngestionPipeline

pipeline = DataIngestionPipeline()
df = pipeline.ingest_csv_data("data.csv")
```

### Feature Engineering (`training/feature_engineering.py`)
```python
from training.feature_engineering import FeatureEngineeringPipeline

pipeline = FeatureEngineeringPipeline()
processed_df = pipeline.engineer_features(df, target_column='target')
```

### Model Training (`training/model_training.py`)
```python
from training.model_training import ModelTrainingPipeline

pipeline = ModelTrainingPipeline()
results = pipeline.train_multiple_models(X, y)
```

### Model Evaluation (`training/model_evaluation.py`)
```python
from training.model_evaluation import ModelEvaluationPipeline

evaluator = ModelEvaluationPipeline()
results = evaluator.comprehensive_evaluation(model, X_test, y_test)
```

## 🎯 Model Registry

### Register Models
```python
from model_registry.mlflow_registry import MLflowModelRegistry

registry = MLflowModelRegistry()
version = registry.register_model(model, "my_model")
```

### Promote Models
```bash
# Promote model to production
./scripts/run_training.sh promote my_model 1 Production
```

### Serve Models
```bash
# Get model predictions
curl -X POST "http://localhost:8001/predict/my_model" \
  -H "Content-Type: application/json" \
  -d '{"data": [[1.0, 2.0, 3.0]]}'
```

## 📚 Jupyter Notebooks

Explore the platform with interactive notebooks:

1. **Data Exploration** (`notebooks/01_data_exploration.ipynb`)
   - Dataset analysis and visualization
   - Quick model training with MLflow tracking
   - Feature importance analysis

2. **Advanced Training** (create your own)
   - Custom model development
   - Hyperparameter optimization
   - Model comparison studies

## 🔍 Monitoring and Management

### Check Pipeline Status
```bash
./scripts/run_training.sh status
```

### List Experiments and Models
```bash
# List MLflow experiments
./scripts/run_training.sh experiments

# List registered models
./scripts/run_training.sh models

# Get specific model info
./scripts/run_training.sh models my_model
```

### View Logs
```bash
# View all services
docker-compose logs -f

# View specific service
docker-compose logs -f airflow-scheduler
docker-compose logs -f mlflow
```

## 🏭 Production Deployment

### Model Serving API
The platform includes a FastAPI-based model serving service:

```python
# Health check
GET /health

# List models
GET /models

# Make predictions
POST /predict/{model_name}

# Get model metadata
GET /models/{model_name}/metadata

# Promote model
POST /models/{model_name}/promote
```

### Scaling Considerations
- **Airflow**: Add more workers for parallel task execution
- **MLflow**: Use external database and object storage for production
- **Model Serving**: Deploy multiple instances behind a load balancer

## 🔧 Configuration

### Environment Variables
Key configuration options in `docker-compose.yml`:

```yaml
# MLflow Configuration
MLFLOW_BACKEND_STORE_URI: postgresql://mlflow:mlflow@postgres:5432/mlflow
MLFLOW_DEFAULT_ARTIFACT_ROOT: s3://mlflow/artifacts

# Airflow Configuration
AIRFLOW__CORE__EXECUTOR: CeleryExecutor
AIRFLOW__DATABASE__SQL_ALCHEMY_CONN: postgresql+psycopg2://airflow:airflow@airflow-postgres:5432/airflow
```

### Custom Training Modules
Add your own training modules to the `training/` directory and import them in your DAGs.

## 🛡️ Security

- Change default passwords in production
- Use proper authentication for MLflow and Airflow
- Secure MinIO with proper access keys
- Use HTTPS in production deployments

## 🐛 Troubleshooting

### Common Issues

1. **Services not starting**: Check Docker resources (8GB+ RAM recommended)
2. **DAG not appearing**: Check Airflow logs and DAG syntax
3. **MLflow connection issues**: Verify MLflow service is running
4. **Model serving errors**: Check model registration and serving logs

### Debug Commands
```bash
# Check service status
docker-compose ps

# View service logs
docker-compose logs [service-name]

# Restart services
docker-compose restart [service-name]

# Clean restart
docker-compose down && docker-compose up -d
```

## 📈 Performance Optimization

### Airflow Optimization
- Increase worker concurrency
- Use appropriate executor (Celery for scaling)
- Optimize DAG scheduling intervals

### MLflow Optimization
- Use external database for metadata
- Configure proper artifact storage
- Enable model caching in serving

### Training Optimization
- Use GPU-enabled containers for deep learning
- Implement data caching strategies
- Parallelize feature engineering

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Submit pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

For issues and questions:
1. Check the troubleshooting section
2. Review service logs
3. Create an issue with detailed information

---

**Happy Machine Learning! 🚀**