# Insight AI — Customer Purchase Prediction & Product Recommendation

<div align="center">

### Predict customer intent. Discover product connections.

**An end-to-end machine learning platform combining customer purchase prediction and intelligent product recommendations for e-commerce applications.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Visit%20App-3B82F6?style=for-the-badge&logo=vercel&logoColor=white)](https://isnght-mijhta1qx-acme-4a68.vercel.app)

[![Python](https://img.shields.io/badge/Python-ML%20Backend-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Model-189F7A?style=for-the-badge)](https://xgboost.readthedocs.io/)

[**Live Application**](https://isnght-mijhta1qx-acme-4a68.vercel.app) · [Overview](#overview) · [Features](#features) · [Architecture](#architecture) · [Tech Stack](#tech-stack) · [Machine Learning](#machine-learning-components) · [Datasets](#datasets) · [Project Structure](#project-structure) · [Quick Start](#quick-start) · [API Reference](#api-reference) · [Claude MCP](#mcp-server) · [Model Deployment](#model-serialization-deployment) · [Model Evaluation](#model-evaluation) · [Applications](#potential-applications) · [Roadmap](#roadmap) · [Contributing](#contributing) · [License](#license) · [Author](#author)

</div>

---

<a id="overview"></a>
## 🛍️ Overview

**Insight AI** is an end-to-end machine learning platform designed to help e-commerce businesses understand customer purchasing behavior and discover relationships between products.

Instead of treating purchase prediction and product recommendations as separate problems, Insight AI brings both capabilities together in a single FastAPI application.

The platform consists of two machine learning components:

- **Customer Purchase Prediction:** Analyzes website browsing behavior to estimate whether a visitor is likely to complete a purchase.
- **Product Recommendation:** Uses historical transaction data and cosine similarity to identify products related to a selected item.

The system also provides purchase probabilities, prediction confidence, model performance metrics, and product similarity scores through REST API endpoints.

> 🌐 **Explore the application:** [Insight AI — Live Demo](https://isnght-mijhta1qx-acme-4a68.vercel.app)

> ⚙️ **Backend API:** [FastAPI Application](https://product-recomendation-and-customer-purchase-syestem.fastapicloud.dev)

---

<a id="features"></a>
## ✨ Features

| | Feature | Description |
|---|---|---|
| 🧠 | **Purchase Prediction** | Predicts whether an online visitor is likely to generate revenue. |
| 🤖 | **Multiple ML Algorithms** | Compares five classification algorithms to identify the best-performing model. |
| 🎯 | **Automatic Model Selection** | Selects the final prediction model based on F1 Score. |
| 📊 | **Purchase Probability** | Returns the estimated probability of a customer making a purchase. |
| 🔍 | **Prediction Confidence** | Provides confidence information alongside predictions. |
| 🛒 | **Product Recommendations** | Finds similar products using historical purchasing patterns. |
| 📐 | **Cosine Similarity** | Measures relationships between products using customer interaction vectors. |
| 📈 | **Model Evaluation** | Reports accuracy, precision, recall, and F1 Score. |
| ⚡ | **Fast REST API** | Provides prediction and recommendation endpoints through FastAPI. |
| 📚 | **API Documentation** | Automatically generated interactive Swagger documentation. |
| 💾 | **Model Serialization** | Loads the saved prediction and recommendation system without retraining. |
| ❤️ | **Health Monitoring** | Provides an API health endpoint to check system availability. |

---

<a id="architecture"></a>
## 🏗️ Architecture

Insight AI combines two independent machine learning workflows behind a unified FastAPI backend.

```mermaid
flowchart TB
    U[User] --> F[Insight AI Frontend]
    F --> API[FastAPI Backend]

    API --> P[Customer Purchase Prediction]
    API --> R[Product Recommendation]

    subgraph PPL["Prediction Pipeline"]
        D1[Online Shoppers Intention] --> PP[Preprocessing]
        PP --> ML[ML Model Comparison]
        ML --> BEST[Best Model Selection]
        BEST --> PR[Purchase Prediction]
        PR --> PROB[Purchase Probability]
    end

    subgraph RPL["Recommendation Pipeline"]
        D2[Online Retail Dataset] --> CLEAN[Data Cleaning]
        CLEAN --> MATRIX[Customer-Product Matrix]
        MATRIX --> TRANS[Product-Customer Matrix]
        TRANS --> SIM[Cosine Similarity]
        SIM --> TOP[Top-N Recommendations]
    end

    P --> PPL
    R --> RPL

    PROB --> API
    TOP --> API
    API --> F
```

### How It Works

**1. Customer Purchase Prediction**

1. Customer browsing data is submitted to the API.
2. Input features pass through the preprocessing pipeline.
3. The selected classification model analyzes the visitor's behavior.
4. The system generates a purchase prediction and probability.
5. The API returns the result along with model information.

**2. Product Recommendation**

1. Historical transaction data is cleaned.
2. A customer-product interaction matrix is generated.
3. The matrix is transposed to create product-customer interaction vectors.
4. Cosine similarity measures relationships between products.
5. The system retrieves the most similar products.
6. Top-N recommendations are returned with descriptions and similarity scores.

---

<a id="tech-stack"></a>
## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| **Language** | Python |
| **Data Processing** | Pandas, NumPy |
| **Machine Learning** | Scikit-learn |
| **Gradient Boosting** | XGBoost |
| **Preprocessing** | OneHotEncoder, MinMaxScaler |
| **Feature Selection** | SelectKBest, Chi-Square |
| **Recommendation Algorithm** | Cosine Similarity |
| **Backend** | FastAPI |
| **API Validation** | Pydantic |
| **ASGI Server** | Uvicorn |
| **Model Serialization** | Pickle |
| **Datasets** | Online Shoppers Intention, Online Retail |

---

<a id="machine-learning-components"></a>
## 🧠 Machine Learning Components

### 1. Customer Purchase Prediction

The purchase prediction component uses the **Online Shoppers Intention** dataset to classify whether a website visitor will generate revenue.

#### Classification Algorithms

Five classification algorithms are trained and compared:

| Model | Approach |
|---|---|
| Logistic Regression | Linear classification |
| Decision Tree | Rule-based classification |
| Random Forest | Ensemble learning |
| Gradient Boosting | Sequential boosting |
| XGBoost | Optimized gradient boosting |

The final model is selected according to its F1 Score.

#### Input Features

The dataset includes customer browsing and session information:

- Administrative and Administrative Duration
- Informational and Informational Duration
- Product Related and Product Related Duration
- Bounce Rates
- Exit Rates
- Page Values
- Special Day
- Month
- Operating Systems
- Browser
- Region
- Traffic Type
- Visitor Type
- Weekend

**Target Variable:** `Revenue`

#### Preprocessing Pipeline

```text
Raw Dataset
    ↓
Train/Test Split
    ↓
Categorical Encoding
    ↓
Numerical Scaling
    ↓
Feature Selection
    ↓
Model Training
    ↓
Model Evaluation
    ↓
Best Model Selection
    ↓
Purchase Prediction
```

Preprocessing techniques:

- `OneHotEncoder` for categorical features.
- `MinMaxScaler` for numerical features.
- `SelectKBest` with Chi-Square for feature selection.

#### Prediction Output

The system can return:

- Purchase prediction
- Purchase probability
- Prediction confidence
- Selected model
- Model performance metrics

---

### 2. Product Recommendation System

The recommendation component uses the **Online Retail** transactional dataset.

It identifies relationships between products based on historical customer purchasing behavior.

Rather than recommending products based only on their descriptions, the system analyzes customer-product interactions.

#### Recommendation Workflow

```text
Online Retail Dataset
       ↓
Data Cleaning
       ↓
Remove Missing Customer IDs
       ↓
Remove Invalid Quantities
       ↓
Remove Invalid Prices
       ↓
Remove Cancelled Orders
       ↓
Customer-Product Matrix
       ↓
Transpose Matrix
       ↓
Cosine Similarity
       ↓
Find Similar Products
       ↓
Top-N Recommendations
```

#### Recommendation Methodology

**Customer-Product Interaction Matrix**

A matrix is constructed using customers as rows, products as columns, and purchased quantities as interaction values.

**Product-Customer Matrix**

The interaction matrix is transposed so that each product is represented by its customer interaction vector.

**Cosine Similarity**

Cosine similarity measures the similarity between product interaction vectors.

\[
\text{Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

**Top-N Recommendations**

When a product `StockCode` is provided, the system retrieves products with the highest similarity scores.

Each recommendation includes:

- StockCode
- Product Description
- Similarity Score

---

<a id="datasets"></a>
## 📊 Datasets

### Online Shoppers Intention

Used for customer purchase prediction.

The dataset contains browsing behavior and session-level information from online visitors.

**Target:** `Revenue`

The target indicates whether a visitor completed a purchase.

### Online Retail

Used for product recommendations.

The dataset contains historical retail transactions.

| Column | Description |
|---|---|
| InvoiceNo | Transaction identifier |
| StockCode | Product identifier |
| Description | Product description |
| Quantity | Purchased quantity |
| InvoiceDate | Transaction date |
| UnitPrice | Product unit price |
| CustomerID | Customer identifier |
| Country | Customer country |

The dataset is cleaned before generating the customer-product interaction matrix.

---

<a id="project-structure"></a>
## 📁 Project Structure

```text
Insight-AI/
│
├── model/
│   ├── __init__.py
│   ├── customer_system.py
│   ├── predict.py
│   └── customer_purchase_recommendation.pkl
│
├── schemas/
│   ├── prediction_response.py
│   ├── recommendation_input.py
│   └── user_input.py
│
├── app.py
├── servers.py
├── fix_pickle.py
├── check_models.py
│
├── customer_purchase_recommendation.pkl
├── Online Retail.xlsx
├── top_10_recommendations.csv
│
├── requirements.txt
└── README.md
```

---

<a id="quick-start"></a>
## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- pip
- Git

### 1. Clone the Repository

Replace `REPOSITORY-NAME` with the actual name of your GitHub repository.

```bash
git clone https://github.com/safi-datascientist/REPOSITORY-NAME.git
cd REPOSITORY-NAME
```

### 2. Create a Virtual Environment

```bash
python -m venv venv50
```

Activate it:

**Windows PowerShell**

```powershell
.\venv50\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source venv50/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the API

```bash
uvicorn app:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

### 5. Open API Documentation

Visit:

```text
http://127.0.0.1:8000/docs
```

Use Swagger UI to test purchase prediction and product recommendation endpoints.

---

<a id="api-reference"></a>
## 📡 API Reference

The FastAPI backend exposes endpoints for system information, health monitoring, customer purchase prediction, and product recommendations.

### Endpoint Summary

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Returns basic API information. |
| `GET` | `/health` | Checks API and model loading status. |
| `POST` | `/predict` | Predicts customer purchase behavior. |
| `POST` | `/recommend` | Generates similar product recommendations. |

### 1. Home

```http
GET /
```

Example response:

```json
{
    "message": "Customer Purchase & Recommendation API",
    "status": "ok",
    "version": "1.0.0"
}
```

### 2. Health Check

```http
GET /health
```

Example response:

```json
{
    "status": "ok",
    "version": "1.0.0",
    "model_loaded": true
}
```

### 3. Customer Purchase Prediction

```http
POST /predict
```

Accepts customer browsing information and returns a purchase prediction.

Example response:

```json
{
    "prediction": true,
    "purchase_probability": 0.82,
    "confidence": 0.82,
    "selected_model": "Random Forest"
}
```

The exact request fields are defined in:

```text
schemas/user_input.py
```

### 4. Product Recommendation

```http
POST /recommend
```

Accepts a product StockCode and the desired number of recommendations.

**Example request:**

```json
{
    "stock_code": "85123A",
    "n": 5
}
```

**Example response:**

```json
{
    "stock_code": "85123A",
    "number_of_recommendations": 5,
    "recommendations": [
        {
            "StockCode": "22423",
            "Description": "REGENCY CAKESTAND 3 TIER",
            "Similarity": 0.91
        }
    ]
}
```

---

<a id="mcp-server"></a>
## 🔌 Use Insight AI in Claude (MCP)

The API is also exposed as an MCP server (`servers.py`), so Claude can call the prediction and recommendation endpoints as tools.

<div align="center">

[![Claude Desktop](https://img.shields.io/badge/Claude%20Desktop-D97757?style=for-the-badge&logo=claude&logoColor=white)](https://claude.ai/download)
[![Claude Web](https://img.shields.io/badge/Claude%20Web-191919?style=for-the-badge&logo=anthropic&logoColor=white)](https://claude.ai)
[![MCP](https://img.shields.io/badge/MCP-000000?style=for-the-badge&logo=modelcontextprotocol&logoColor=white)](https://modelcontextprotocol.io)
[![FastMCP](https://img.shields.io/badge/FastMCP-1C7FA8?style=for-the-badge&logo=modelcontextprotocol&logoColor=white)](https://gofastmcp.com)
[![FastMCP Gateway](https://img.shields.io/badge/FastMCP%20Gateway-070E10?style=for-the-badge&logo=prefect&logoColor=white)](https://horizon.prefect.io)
[![uv](https://img.shields.io/badge/uv-DE5FE9?style=for-the-badge&logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![Node.js](https://img.shields.io/badge/Node.js-5FA04E?style=for-the-badge&logo=nodedotjs&logoColor=white)](https://nodejs.org)
[![mcp--remote](https://img.shields.io/badge/mcp--remote-CB3837?style=for-the-badge&logo=npm&logoColor=white)](https://www.npmjs.com/package/mcp-remote)
[![GitHub Repo](https://img.shields.io/badge/GitHub%20Repo-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/safi-datascientist/Customer-Purchase-Prediction-Intelligent-Product-Recommendation-System)

</div>

| Method | Best for | What you need |
|---|---|---|
| [Local](#mcp-local) | Development on your own PC | Claude Desktop, uv |
| [Connector](#mcp-connector) | Claude web and desktop | A deployed server URL |
| [Proxy](#mcp-proxy) | Reaching the deployed server through a config file | Claude Desktop, Node.js |

<a id="mcp-local"></a>
### 1. Local setup (Claude Desktop)

1. Clone the project and install its packages:

   ```bash
   git clone https://github.com/safi-datascientist/Customer-Purchase-Prediction-Intelligent-Product-Recommendation-System.git
   cd Customer-Purchase-Prediction-Intelligent-Product-Recommendation-System
   uv sync
   ```

2. In Claude Desktop, open **Settings → Developer → Edit Config**.
3. Add this to `claude_desktop_config.json`, using your own folder path:

   ```json
   {
     "mcpServers": {
       "insight-ai": {
         "command": "uv",
         "args": [
           "--directory",
           "C:\\path\\to\\project",
           "run",
           "fastmcp",
           "run",
           "servers.py"
         ]
       }
     }
   }
   ```

4. Quit Claude Desktop completely (also from the system tray), then reopen it.

On macOS, use a path such as `/Users/you/project`.

<a id="mcp-connector"></a>
### 2. Custom connector (remote server)

First deploy the repo on [FastMCP Gateway](https://horizon.prefect.io) with branch `main` and entrypoint `servers.py:mcp`. The deployed server URL is `https://insightai.fastmcp.app/mcp`.

1. In Claude, open **Customize → Connectors**.
2. Click **+ Add**, then **Add custom connector**.
3. Paste your server URL, including `/mcp`, and continue.
4. Check the name and authentication settings, then click **Add**.
5. Click **Connect** and sign in if asked.

On Team and Enterprise plans, an owner must add the connector first. See [Claude's custom connector guide](https://support.claude.com/en/articles/11175166-get-started-with-custom-connectors-using-remote-mcp).

<a id="mcp-proxy"></a>
### 3. Proxy method (mcp-remote)

`mcp-remote` runs on your PC and forwards Claude Desktop's requests to the deployed server. Install [Node.js](https://nodejs.org), then add this to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "insight-ai-proxy": {
      "command": "npx",
      "args": ["-y", "mcp-remote", "https://insightai.fastmcp.app/mcp"]
    }
  }
}
```

Restart Claude Desktop. If a browser window opens, sign in to approve access.

If your config already has `mcpServers`, add the new entry inside it instead of creating a second block.

### Try it

Ask Claude: *"Using Insight AI, recommend 5 products similar to stock code 85123A."*

### Troubleshooting

| Problem | Fix |
|---|---|
| Server doesn't appear | Check the JSON for missing commas, then fully restart Claude Desktop. |
| `uv` or `npx` not found | Use the full path to the program. On Windows, find it with `where uv` or `where npx`. |
| `No module named ...` | Run `uv sync`, or add the package with `uv add`. |
| Connector fails | Confirm the URL ends in `/mcp` and the latest deployment succeeded. |

---

<a id="model-serialization-deployment"></a>
## 💾 Model Serialization & Deployment

The trained prediction pipeline and recommendation system are serialized into a single Pickle file:

```text
customer_purchase_recommendation.pkl
```

The saved object contains:

- Customer purchase prediction pipeline
- Product similarity matrix
- Product information
- Model performance metrics
- Selected model name

This allows the FastAPI application to load the trained machine learning system without repeating the training process every time the application starts.

### Model Loading

The `CustomerSystem` class is defined separately in:

```text
model/customer_system.py
```

The API loads the saved system through:

```text
model/predict.py
```

Keeping the class definition in its original module is important because the serialized Pickle object references that class during deserialization.

---

<a id="model-evaluation"></a>
## 📈 Model Evaluation

The classification models are evaluated using four performance metrics.

| Metric | Purpose |
|---|---|
| **Accuracy** | Measures the proportion of correctly classified observations. |
| **Precision** | Measures how many predicted purchasers were actual purchasers. |
| **Recall** | Measures how many actual purchasers were correctly identified. |
| **F1 Score** | Balances precision and recall. |

The final purchase prediction model is selected based on the highest F1 Score.

---

<a id="potential-applications"></a>
## 🎯 Potential Applications

Insight AI can support several e-commerce use cases:

- Customer purchase likelihood estimation
- Customer behavior analysis
- Product discovery
- Similar product recommendations
- Cross-selling opportunities
- Personalized shopping experiences
- E-commerce decision support

---

<a id="roadmap"></a>
## 🗺️ Roadmap

Potential improvements for future versions:

- [ ] Customer-specific product recommendations
- [ ] Collaborative filtering
- [ ] Hybrid recommendation system
- [ ] Recommendation performance tracking
- [ ] Model performance monitoring
- [ ] Automated model retraining
- [ ] Database integration instead of static files
- [ ] Docker containerization
- [ ] Expanded customer behavior analytics

---

<a id="contributing"></a>
## 🤝 Contributing

Contributions, suggestions, bug reports, and feature requests are welcome.

1. Fork the repository.
2. Create a feature branch:

   ```bash
   git checkout -b feature/amazing-feature
   ```

3. Commit your changes:

   ```bash
   git commit -m "Add amazing feature"
   ```

4. Push your branch:

   ```bash
   git push origin feature/amazing-feature
   ```

5. Open a Pull Request.

---

<a id="license"></a>
## 📄 License

This project is intended for educational and portfolio purposes.

---

<a id="author"></a>
## 👤 Author

**Safi Hamid**

Machine Learning / Data Science

- 🌐 [Live Application — Insight AI](https://isnght-mijhta1qx-acme-4a68.vercel.app)
- 💻 [GitHub — safi-datascientist](https://github.com/safi-datascientist)

---

<div align="center">

**If you find Insight AI interesting, consider giving the repository a ⭐**

*Insight AI · Predictive Analytics & Product Intelligence · 2026*

</div>
