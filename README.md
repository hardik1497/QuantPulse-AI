# QuantPulse AI — Wealth Management & Stock Signal Engine

**Course Project – Build AI with AWS**

---

# Overview

This project demonstrates an end-to-end AI-powered robo advisor that delivers stock trading recommendations through a machine learning model and a conversational chatbot interface. Instead of relying on fixed rule-based strategies, the system learns from historical market data to generate adaptive trading signals and uses Generative AI to explain every recommendation in clear, investor-friendly language.

The entire solution is built using a fully serverless AWS architecture, combining machine learning, cloud-native services, and conversational AI into a scalable wealth management application.

---

# System Architecture

```
Yahoo Finance
      │
      ▼
Amazon S3 (Historical Market Data)
      │
      ▼
Model Training (Jupyter Notebook)
      │
      ▼
Export Model Parameters (JSON)
      │
      ▼
Amazon S3
      │
      ▼
AWS Lambda (Inference + Bedrock Explanation)
      │
      ▼
Amazon DynamoDB
      │
      ▼
API Gateway / Amazon Lex
      │
      ▼
End Users
```

The complete architecture is illustrated in **Architecture_Diagram.png**.

---

# AWS Services

| AWS Service | Role |
|-------------|------|
| **Amazon S3** | Stores historical stock data and exported model parameters |
| **AWS Lambda** | Executes model inference and handles chatbot fulfillment |
| **Amazon API Gateway** | Exposes the inference Lambda as a REST API |
| **Amazon DynamoDB** | Persists generated recommendations and explanations |
| **Amazon Lex** | Provides the conversational chatbot interface |
| **Amazon Bedrock** | Generates human-readable explanations using Generative AI |

---

# Dataset

Historical stock market data is collected using the **Yahoo Finance (`yfinance`)** API for the top 50 companies by market capitalization.

### Engineered Features

- Daily return (1-day)
- 10-day Simple Moving Average (SMA)
- 30-day Simple Moving Average (SMA)
- 10-day rolling volatility
- 10-day momentum

### Prediction Target

The model predicts whether the **next day's closing price** will be higher than the current day's closing price.

---

# Machine Learning Models

Two supervised learning models were trained and evaluated.

| Model | Purpose |
|--------|---------|
| **Logistic Regression** | Final deployment model |
| **Random Forest** | Performance comparison |

Logistic Regression was selected because it provides strong performance while remaining lightweight enough for AWS Lambda deployment without external machine learning dependencies.

Complete evaluation metrics, model comparisons, and cumulative return backtesting are available in:

```
Week4_Model_Training.ipynb
```

Performance visualization:

```
plots/cumulative_return_comparison.png
```

---

# Deployment Strategy

Instead of packaging the complete scikit-learn model (along with NumPy and SciPy), only the trained Logistic Regression coefficients are exported into a lightweight JSON file:

```
model_params.json
```

The Lambda function reconstructs the prediction logic using standard Python code during runtime.

This approach offers several advantages:

- Eliminates the AWS Lambda 250 MB deployment package limitation
- Reduces cold-start latency
- Simplifies deployment
- Preserves the trained model's predictive behavior

---

# Generative AI Integration

After generating a BUY, HOLD, or SELL prediction, the Lambda function sends the signal and confidence score to **Amazon Bedrock (Titan Text)**.

Bedrock produces:

- A concise investment recommendation
- A plain-English explanation of the prediction
- A brief investment risk disclaimer

If Bedrock is unavailable, the application automatically falls back to a predefined template-based explanation to ensure uninterrupted service.

---

# Conversational Chatbot

The project includes an Amazon Lex chatbot named:

```
RoboAdvisorBot
```

The chatbot enables users to request stock recommendations conversationally.

Example:

> "What's your recommendation for AAPL?"

The bot uses:

- Intent: **GetRecommendation**
- Slot: **Ticker**

The fulfillment Lambda function:

```
RoboAdvisorLexFulfillment
```

performs the following tasks:

- Retrieves model parameters from Amazon S3
- Generates a trading recommendation
- Stores results in DynamoDB
- Returns the recommendation directly inside the chatbot conversation

Both the chatbot Lambda and the API Gateway Lambda share the same backend resources.

---

# Cross-Region Deployment

Amazon Lex is unavailable in several AWS regions, including **ap-south-1 (Mumbai)** where the project's core infrastructure resides.

To accommodate this limitation:

- Core services (S3, DynamoDB, primary Lambda) remain in **Mumbai**
- The Lex fulfillment Lambda is deployed in **Singapore (ap-southeast-1)**

The fulfillment function accesses Mumbai resources using explicit `region_name` configuration in boto3, allowing all services to operate seamlessly without duplicating infrastructure or datasets.

---

# Business Problem

Traditional wealth management platforms often depend on manual advisors or fixed trading rules that require ongoing human intervention.

This project demonstrates how a cloud-native AI system can:

- Learn from historical market behavior
- Automatically generate trading recommendations
- Explain recommendations in natural language
- Deliver advice through a conversational chatbot

The generated explanations are stored alongside predictions, improving transparency and auditability for both advisors and investors.

---

# Key Outcomes

- Logistic Regression achieved better cumulative returns than a buy-and-hold strategy during the evaluated backtest period (results vary across different assets and timeframes).
- A complete serverless architecture using AWS services can successfully support an end-to-end AI wealth management workflow.
- Exporting lightweight model parameters instead of full ML artifacts is an efficient deployment strategy for AWS Lambda.
- Cross-region deployment provides a practical solution when AWS service availability differs across regions.
- Amazon Bedrock successfully transforms numerical model outputs into clear, investor-friendly explanations while including appropriate investment risk disclosures.

---

# Repository Structure

```
.
├── Week4_Model_Training.ipynb
├── lambda_function.py
├── model_params.json
├── raw_ohlcv_top50.csv
├── plots/
│   └── cumulative_return_comparison.png
├── Architecture_Diagram.png
└── README.md
```

---

# Reproducing the Project

### 1. Train the Model

Execute:

```
Week4_Model_Training.ipynb
```

This notebook:

- Downloads historical market data
- Performs feature engineering
- Trains both machine learning models
- Evaluates performance
- Exports `model_params.json`

---

### 2. Upload Assets

Upload the following files to Amazon S3:

- `raw_ohlcv_top50.csv`
- `model_params.json`

---

### 3. Deploy Lambda

Deploy:

```
lambda_function.py
```

Runtime:

```
Python 3.11
```

Configure these environment variables:

```
MODEL_BUCKET
MODEL_KEY
TABLE_NAME
BEDROCK_MODEL_ID
RESOURCE_REGION
```

`RESOURCE_REGION` is only necessary when accessing AWS resources across regions (such as the Lex deployment).

---

### 4. Create DynamoDB

Create a table named:

```
RoboAdvisorRecommendations
```

Partition key:

```
ticker
```

---

### 5. Configure API Gateway

Create a REST API and connect it to the inference Lambda function.

---

### 6. Create Amazon Lex Bot

Create a chatbot with:

- Intent: `GetRecommendation`
- Slot: `Ticker`
- Fulfillment: `RoboAdvisorLexFulfillment`

Once deployed, users can request stock recommendations conversationally through Amazon Lex.
