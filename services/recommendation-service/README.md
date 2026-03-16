# Two-Stage Recommendation System

A comprehensive recommendation engine implementing a two-stage approach with candidate generation and neural ranking.

## Architecture

### Stage 1: Candidate Generation
- **Two-Tower Neural Network**: Learns user and item embeddings for similarity matching
- **Collaborative Filtering**: Finds users with similar preferences
- **Content-Based Filtering**: Matches content attributes to user preferences
- **Popularity-Based**: Includes trending content

### Stage 2: Ranking
- **Deep Neural Network**: Ranks candidates using rich feature sets
- **Multi-Feature Input**: User demographics, content metadata, interaction context
- **Personalized Scoring**: Combines multiple signals for final recommendations

## Features

- ✅ **Two-Stage Architecture**: Efficient candidate generation + precise ranking
- ✅ **Neural Networks**: PyTorch-based deep learning models
- ✅ **Feature Engineering**: Comprehensive user, item, and context features
- ✅ **Training Pipeline**: End-to-end model training and evaluation
- ✅ **Inference API**: REST API for real-time recommendations
- ✅ **Example Dataset**: Synthetic data generator for testing
- ✅ **Batch Processing**: Support for multiple user recommendations
- ✅ **Model Persistence**: Save and load trained models
- ✅ **Evaluation Metrics**: Comprehensive model evaluation

## Quick Start

### 1. Install Dependencies

```bash
pip install torch pandas scikit-learn fastapi uvicorn sqlalchemy
```

### 2. Generate Example Dataset

```bash
cd services/recommendation-service
python data/example_dataset.py --output-dir data/ --num-users 1000 --num-items 500
```

### 3. Run Complete Demo

```bash
python examples/complete_example.py --mode quick
```

### 4. Start API Server

```bash
python examples/complete_example.py --mode api
```

## API Usage

### Generate Recommendations

```bash
curl -X POST "http://localhost:8006/recommend" \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": 123,
    "user_interactions": [
      {
        "content_id": 456,
        "interaction_type": "view",
        "rating": 4.5
      }
    ],
    "num_recommendations": 10,
    "include_explanations": true
  }'
```

### Train Models

```bash
curl -X POST "http://localhost:8006/train" \
  -H "Content-Type: application/json" \
  -d '{
    "start_date": "2024-01-01T00:00:00",
    "end_date": "2024-12-31T23:59:59"
  }'
```

### Check Model Status

```bash
curl "http://localhost:8006/status"
```

## Training Pipeline

### 1. Data Preparation

```python
from training.training_pipeline import TrainingPipeline

pipeline = TrainingPipeline()
train_data, val_data, test_data = await pipeline.prepare_training_data(db)
```

### 2. Model Training

```python
training_results = await pipeline.train_models(train_data, val_data)
```

### 3. Model Evaluation

```python
evaluation_results = await pipeline.evaluate_models(test_data)
```

## Model Architecture

### Two-Tower Model

```python
class TwoTowerModel(nn.Module):
    def __init__(self, user_feature_dim, item_feature_dim, embedding_dim=128):
        # User tower: user_features -> user_embedding
        # Item tower: item_features -> item_embedding
        # Similarity: cosine(user_embedding, item_embedding)
```

### Ranking Model

```python
class RankingModel(nn.Module):
    def __init__(self, feature_dim, hidden_dims=[512, 256, 128, 64]):
        # Deep network: combined_features -> ranking_score
        # Output: probability of positive interaction
```

## Feature Engineering

### User Features
- Demographics (age, gender, location)
- Behavior patterns (activity level, preferences)
- Historical interactions (ratings, engagement)
- Temporal patterns (time of day, seasonality)

### Item Features
- Content metadata (type, category, quality)
- Popularity metrics (views, likes, shares)
- Temporal features (recency, trending)
- Content attributes (duration, language, tags)

### Context Features
- Interaction context (device, platform, time)
- User-item similarity scores
- Collaborative filtering signals
- Content-based matching scores

## Configuration

### Training Configuration

```json
{
  "model_params": {
    "two_tower": {
      "embedding_dim": 128,
      "hidden_dims": [256, 128],
      "dropout_rate": 0.2
    },
    "ranking": {
      "hidden_dims": [512, 256, 128, 64],
      "dropout_rate": 0.3
    }
  },
  "training_params": {
    "epochs": 100,
    "batch_size": 1024,
    "learning_rate": 0.001,
    "validation_split": 0.2
  }
}
```

## File Structure

```
services/recommendation-service/
├── engines/
│   ├── two_stage_recommender.py    # Main recommendation engine
│   ├── candidate_generation.py     # Stage 1: Candidate generation
│   └── feature_engineering.py      # Feature extraction
├── training/
│   └── training_pipeline.py        # Complete training pipeline
├── api/
│   └── inference_api.py            # REST API for inference
├── data/
│   └── example_dataset.py          # Synthetic data generator
├── examples/
│   └── complete_example.py         # End-to-end demo
├── models/                         # Saved model files
├── config/                         # Configuration files
└── README.md                       # This file
```

## Performance Metrics

### Candidate Generation (Stage 1)
- **Recall@100**: Percentage of relevant items in candidate pool
- **Diversity**: Variety of content types and categories
- **Coverage**: Percentage of catalog items that can be recommended

### Ranking (Stage 2)
- **Precision@K**: Accuracy of top-K recommendations
- **NDCG@K**: Normalized discounted cumulative gain
- **AUC**: Area under ROC curve for binary relevance

### End-to-End System
- **Click-Through Rate**: Percentage of recommendations clicked
- **Conversion Rate**: Percentage leading to desired actions
- **User Engagement**: Time spent with recommended content

## Scalability

### Training
- **Batch Processing**: Efficient mini-batch training
- **Distributed Training**: Support for multi-GPU training
- **Incremental Updates**: Online learning capabilities

### Inference
- **Real-Time**: Sub-100ms recommendation generation
- **Batch Recommendations**: Process multiple users simultaneously
- **Caching**: Redis integration for frequent requests
- **Load Balancing**: Horizontal scaling support

## Advanced Features

### Model Ensemble
- Combine multiple models for better performance
- Weighted voting based on model confidence
- A/B testing framework for model comparison

### Cold Start Handling
- Content-based recommendations for new users
- Popularity-based fallbacks
- Demographic-based initial preferences

### Explainable Recommendations
- Strategy-based explanations
- Feature importance analysis
- Similar user/item explanations

## Monitoring and Logging

### Model Performance
- Real-time accuracy metrics
- Drift detection for model degradation
- A/B testing results tracking

### System Health
- API response times
- Error rates and types
- Resource utilization

### Business Metrics
- User engagement improvements
- Revenue impact tracking
- Content discovery metrics

## Development

### Running Tests

```bash
python -m pytest tests/
```

### Code Quality

```bash
flake8 services/recommendation-service/
black services/recommendation-service/
```

### Docker Deployment

```bash
docker build -t recommendation-service .
docker run -p 8006:8006 recommendation-service
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

MIT License - see LICENSE file for details.