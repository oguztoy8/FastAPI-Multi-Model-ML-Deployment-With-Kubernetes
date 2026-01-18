# FastAPI Multi-Model ML Deployment with Kubernetes (Minikube)

This project demonstrates a production-style **FastAPI Machine Learning platform** deployed on **Kubernetes (Minikube)**.
It serveserves multiple ML models (Scikit-Learn, PyTorch, LangChain LLM) and stores prediction results in a **PostgreSQL database running inside Kubernetes**.

The application is containerized with Docker and deployed as a scalable Kubernetes Deployment with external access via NodePort.

---

## System Architecture

```
User
  ↓
NodePort Service (30080)
  ↓
FastAPI Deployment (Pods)
  ↓
PostgreSQL Service
  ↓
PostgreSQL StatefulSet + Persistent Volume
```

---

## Features

* FastAPI REST API
* 4 Machine Learning endpoints
* PostgreSQL database on Kubernetes
* Persistent storage
* Health check endpoint `/health`
* Scalable deployment (replicas)
* External access via NodePort
* Swagger UI support

---

## Project Structure

```text
project/
├── main.py                 # FastAPI main application
├── models.py               # Database models (SQLModel/Pydantic)
├── database.py             # Database connection and setup
├── requirements.txt        # Python dependencies
├── Dockerfile              # Docker image configuration
├── routers/                # API endpoint routers
│   ├── product_review_llm.py
│   ├── pytorch_sentiment.py
│   ├── advertising.py
│   └── iris.py
├── saved_models/           # ML model files
│   ├── advertising_model.pkl
│   ├── iris_model.pkl
│   ├── label_encoder.pkl
│   ├── sentiment_model.pth
│   └── tokenizer.pkl
└── k8s/
    ├── postgres.yaml       # PostgreSQL Service + StatefulSet
    └── app.yaml            # FastAPI Deployment + NodePort Service
```

---

## Kubernetes Deployment (Minikube)

### Prerequisites

* Docker
* Minikube
* kubectl
* 4GB+ RAM recommended

---

## Step 1 — Start Minikube

```bash
minikube start --memory=4096 --cpus=2
```

Verify cluster:

```bash
kubectl get nodes
minikube ip
```

---

## Step 2 — Build Docker Image inside Minikube

Use Minikube's Docker daemon:

```bash
eval $(minikube docker-env)
docker build -t fastapi-ml:1.0 .
```

Verify image:

```bash
minikube image ls | grep fastapi-ml
```

---

## Step 3 — Create Kubernetes Secrets

Create PostgreSQL password secret:

```bash
kubectl create secret generic pg-secret \
  --from-literal=POSTGRES_PASSWORD='Ankara06'
```

Create application environment secret:

```bash
kubectl create secret generic app-secret \
  --from-literal=SQLALCHEMY_DATABASE_URL='postgresql+psycopg2://train:Ankara06@postgres:5432/traindb' \
  --from-literal=GOOGLE_API_KEY='YOUR_GOOGLE_API_KEY'
```

---

## Step 4 — Deploy PostgreSQL

```bash
kubectl apply -f k8s/postgres.yaml
```

Check:

```bash
kubectl get pods
kubectl get svc postgres
```

Postgres will run as a StatefulSet with persistent volume.

---

## Step 5 — Deploy FastAPI Application

```bash
kubectl apply -f k8s/app.yaml
```

Check:

```bash
kubectl get pods
kubectl get svc fastapi-svc
```

---

## Step 6 — Access the Application

Get Minikube IP:

```bash
minikube ip
```

Open Swagger UI:

```
http://<MINIKUBE_IP>:30080/docs
```

Health check:

```bash
curl http://<MINIKUBE_IP>:30080/health
```

---

## API Endpoints

### 1. Iris Classification

POST `/iris/prediction/iris`

```json
{
  "SepalLengthCm": 5.1,
  "SepalWidthCm": 3.5,
  "PetalLengthCm": 1.4,
  "PetalWidthCm": 0.2
}
```

---

### 2. Advertising Revenue Prediction

POST `/advertising/prediction/advertising`

```json
{
  "tv": 230.1,
  "radio": 37.8,
  "newspaper": 69.2
}
```

---

### 3. Product Review Analysis (LLM)

POST `/product-review/llm/chat`

```json
{
  "user": "john_doe",
  "product": "Wireless Headphones XYZ",
  "review": "Amazing product! 5 stars. Quick delivery and great quality, but quite pricey."
}
```

---

### 4. PyTorch Sentiment Analysis

POST `/pytorch-sentiment/predict`

```json
{
  "comment": "This is a really good product, I liked it very much."
}
```

---

## Database Tables

Automatically created by SQLModel:

| Table                 | Description                   |
| --------------------- | ----------------------------- |
| iris                  | Iris prediction logs          |
| advertising           | Advertising prediction logs   |
| products_review_rates | LLM analysis results          |
| commentpredict        | PyTorch sentiment predictions |

---

## Health Check

```http
GET /health
```

Response:

```json
{"status":"ok"}
```

Used by Kubernetes liveness and readiness probes.

---

## Scaling

Scale replicas:

```bash
kubectl scale deployment fastapi-ml --replicas=3
```

---

## Tech Stack

* FastAPI
* SQLModel
* PostgreSQL
* Docker
* Kubernetes (Minikube)
* Scikit-Learn
* PyTorch
* LangChain (Google Gemini)

---

## Production Notes

* Secrets stored in Kubernetes Secrets
* Database uses Persistent Volume
* Health checks enabled
* Stateless FastAPI pods
* Horizontally scalable

---

## Shutdown

```bash
minikube stop
```

---

## Summary

This project demonstrates a full **MLOps-ready Kubernetes deployment**:

* Containerized ML application
* Kubernetes orchestration
* Persistent database
* Scalable API
* Health monitoring
* Production-grade architecture

---

