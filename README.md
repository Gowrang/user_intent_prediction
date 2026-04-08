# Multi-Label Intent Classification System

A production-ready multi-label intent classification system for support ticket routing, built with Python, scikit-learn, FastAPI, and Docker.

## Features

- **Multi-label classification**: Predicts multiple intents per ticket (e.g., "billing" + "refund")
- **Two model options**: 
  - scikit-learn (TF-IDF + LogisticRegression) - fast, lightweight
  - DistilBERT transformer - higher accuracy (optional)
- **REST API**: FastAPI with single and batch prediction endpoints
- **Docker deployment**: Ready for AWS ECS/Fargate
- **Synthetic data generation**: 10K realistic support tickets included

## Intent Labels

The system classifies tickets into 10 intent categories:
- `account` - Account management issues
- `api` - API integration problems
- `billing` - Payment and billing inquiries
- `cancel` - Cancellation requests
- `login` - Login/authentication issues
- `password` - Password reset/recovery
- `refund` - Refund requests
- `shipping` - Shipping and delivery issues
- `technical` - Technical problems
- `upgrade` - Plan upgrade inquiries

---

## Quick Start

### Fastest Way (Recommended)

```bash
make setup
make run
```

Then open:
- `http://localhost:8000/docs` (Swagger UI)
- `http://localhost:8000/redoc` (ReDoc)
- `http://localhost:8000/health` (health check)

### Manual Setup

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Generate Data & Train Model

```bash
cd src

# Generate synthetic dataset and train
python train.py --generate-data

# This creates:
#   data/synthetic_tickets.csv (10K samples)
#   models/classifier.joblib
#   models/tfidf_vectorizer.joblib
#   models/label_binarizer.joblib
#   models/config.json
#   models/metrics.json
```

### 3. Run the API

```bash
cd src
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### 3.1 Use Swagger UI in Browser

Open `http://localhost:8000/docs` and use **Try it out** on:
- `GET /health` to verify service status
- `POST /predict` for single text
- `POST /predict/batch` for multiple texts

### 4. Test the API

```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I need a refund and want to cancel my subscription"}'

# Batch prediction
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["I cant login", "Where is my order?", "How do I upgrade?"]}'
```

### 5. Run Validation Tests

```bash
# Make sure API is running first
python tests/test_api.py
```

or with Make:

```bash
make test
```

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check and model status |
| `/info` | GET | Model information |
| `/labels` | GET | List of all intent labels |
| `/predict` | POST | Predict intents for single text |
| `/predict/batch` | POST | Batch prediction (max 100) |

### Request/Response Examples

**Single Prediction:**
```json
// POST /predict
{"text": "My payment failed but I was charged twice"}

// Response
{
  "predicted_intents": ["billing"],
  "confidence_scores": {
    "account": 0.12,
    "api": 0.03,
    "billing": 0.89,
    "cancel": 0.08,
    ...
  },
  "threshold": 0.5
}
```

**Batch Prediction:**
```json
// POST /predict/batch
{"texts": ["I need help with billing", "How do I reset my password?"]}

// Response
{
  "predictions": [
    {"predicted_intents": ["billing"], "confidence_scores": {...}, "threshold": 0.5},
    {"predicted_intents": ["password"], "confidence_scores": {...}, "threshold": 0.5}
  ],
  "count": 2
}
```

---

## Docker Deployment

### Local Docker

```bash
# Build and run locally
./deploy.sh build
./deploy.sh run

# Check status
curl http://localhost:8000/health

# View logs
./deploy.sh logs

# Stop
./deploy.sh stop
```

### AWS ECS/Fargate

```bash
# Configure AWS credentials
aws configure

# Set environment variables (optional)
export AWS_REGION=us-east-1
export ECR_REPO=intent-classifier
export ECS_CLUSTER=intent-classifier-cluster

# Full deployment (build, push to ECR, deploy to ECS)
./deploy.sh full

# Or step by step:
./deploy.sh build   # Build Docker image
./deploy.sh push    # Push to ECR
./deploy.sh deploy  # Deploy to ECS

# Check status
./deploy.sh status
```

**Prerequisites for AWS:**
- AWS CLI configured with appropriate permissions
- ECR repository (created automatically)
- ECS cluster (created automatically)
- VPC, subnets, and security groups (must be configured manually)
- IAM role: `ecsTaskExecutionRole`

---

## Training Options

### scikit-learn (Default)

```bash
cd src
python train.py \
  --data data/synthetic_tickets.csv \
  --model-dir models \
  --max-features 10000 \
  --threshold 0.5 \
  --generate-data
```

### DistilBERT Transformer (Optional)

```bash
# Install transformer dependencies
pip install -r requirements-transformer.txt

cd src
python train_transformer.py \
  --data data/synthetic_tickets.csv \
  --model-dir models/transformer \
  --epochs 3 \
  --batch-size 16 \
  --generate-data
```

To use the transformer model in the API:
```bash
MODEL_DIR=/app/models/transformer uvicorn app:app --host 0.0.0.0 --port 8000
```

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_DIR` | `models` | Path to model artifacts |
| `THRESHOLD` | `0.5` | Prediction probability threshold |

### Customizing the Threshold

Lower threshold = more labels predicted (higher recall, lower precision)
Higher threshold = fewer labels predicted (lower recall, higher precision)

```bash
THRESHOLD=0.3 uvicorn app:app --host 0.0.0.0 --port 8000
```

---

## Project Structure

```
user_intent/
├── data/
│   └── synthetic_tickets.csv    # Training data
├── models/
│   ├── classifier.joblib        # Trained classifier
│   ├── tfidf_vectorizer.joblib  # TF-IDF vectorizer
│   ├── label_binarizer.joblib   # Label encoder
│   ├── config.json              # Model config
│   └── metrics.json             # Training metrics
├── src/
│   ├── __init__.py
│   ├── data_generator.py        # Synthetic data generation
│   ├── train.py                 # sklearn training
│   ├── train_transformer.py     # DistilBERT training
│   ├── model.py                 # Inference module
│   └── app.py                   # FastAPI application
├── tests/
│   └── test_api.py              # API tests
├── Dockerfile
├── requirements.txt
├── requirements-transformer.txt
├── deploy.sh
└── README.md
```

---

## Metrics

The model is evaluated with these metrics:

- **Exact Match Ratio**: Fraction of samples where all predicted labels exactly match true labels
- **Hamming Loss**: Fraction of wrong labels (lower is better)
- **F1 Micro**: F1 score aggregated across all labels
- **F1 Macro**: Average F1 score per label

Typical results on synthetic data (sklearn):
- Exact Match: ~0.75-0.85
- Hamming Loss: ~0.02-0.05
- F1 Micro: ~0.85-0.92
- F1 Macro: ~0.85-0.90

---

## License

MIT License
