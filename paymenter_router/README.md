# Machine learning Payment Routing Decision Engine

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-XGBoost-green)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)

# Project Overview

This project implements a **ML-driven payment routing decision engine** designed to determine the optimal payment processor for a transaction using predictive analytics,settlement-aware decisions and graceful degradation.

The system uses machine learning models to evaluate possible transaction routes and select the processor that provides the best balance between:

* Transaction success probability
* Processing latency
* Routing cost

Synthetic transaction data is generated to simulate realistic payment system behaviour such as processor congestion, network conditions, and merchant transaction patterns.

Machine learning models are then trained to predict transaction outcomes and evaluate the best available routing option.

Key technologies used in the system include:

* XGBoost
* scikit-learn
* pandas
* NumPy
* Faker
* scikit-optimize

The project serves as a **research prototype** demonstrating how machine learning can support intelligent routing decisions in payment infrastructure.

# System Architecture

The system follows a modular architecture where each component performs a specific stage in the routing pipeline.

```
payment_router
│
├── data
│   └── synthetic_transactions.csv
│
├── src
│   ├── data_generation.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── route_evaluation.py
│   └── settlement_logic.py
│
├── main.py
├── requirements.txt
└── README.md
```

### Component Description

**Data Generation Module**

Creates synthetic transaction datasets that simulate realistic payment processing conditions such as transaction amount distribution, processor availability, congestion levels, and settlement outcomes.

**Feature Engineering Module**

Transforms raw transaction data into numerical features used by machine learning models. This includes time-based features, processor performance metrics, and transaction context variables.

**Model Training Module**

Trains predictive models for three routing objectives:

| Model         | Purpose                                       |
| ------------- | --------------------------------------------- |
| Success Model | Predict probability of successful transaction |
| Latency Model | Predict transaction processing time           |
| Cost Model    | Predict routing cost                          |

**Route Evaluation Module**

Combines model predictions to evaluate candidate processors and compute a multi-objective routing score.

**Settlement Logic Module**

Applies operational constraints and fallback rules to determine the final processor selection.

# System Architecture Diagram

```
                ```mermaid
flowchart TD

A[Synthetic Data Engine]
B[Feature Engineering]
C[Machine Learning Model Training<br>• Success Model<br>• Latency Model<br>• Cost Model]
D[Route Evaluation<br>Multi-Objective Score]
E[Settlement Decision<br>Logic & Degradation]

A --> B
B --> C
C --> D
D --> E

```

# How the Routing Engine Works

The routing engine operates through the following stages.

### 1. Synthetic Data Generation

The system first generates a dataset of simulated transactions containing:

* merchant transaction data
* payment processor routes
* network congestion indicators
* transaction success outcomes
* latency and routing cost metrics

This dataset is used to train machine learning models.



### 2. Feature Engineering

Raw transaction data is transformed into machine-learning features such as:

* transaction time patterns
* processor congestion levels
* historical success rates
* network load indicators

These features enable the predictive models to identify patterns in routing performance.


### 3. Model Training

Three predictive models are trained using gradient-boosted trees from XGBoost.

The models estimate:

* probability of transaction success
* expected processing latency
* expected routing cost

Hyperparameter optimisation is performed using scikit-optimize.



### 4. Route Prediction

For each candidate payment processor, the trained models generate predictions for:

* success probability
* predicted latency
* predicted routing cost



### 5. Multi-Objective Routing Score

Each processor receives a combined score based on weighted objectives.

```
Score =
0.4 × Success Probability
+ 0.3 × Latency Score
+ 0.3 × Cost Score
```

The processor with the **highest combined score** is selected as the optimal route.

### 6. Settlement Decision Logic

Additional rules ensure operational stability by:

* avoiding heavily congested processors
* rerouting low-probability transactions
* selecting fallback routes when necessary


# How to Run the System

### 1. Install Dependencies

Install required Python libraries.

```
pip install -r requirements.txt
```


### 2. Run the Application

Execute the main program.

```
python main.py
```

The program will:

1. Generate synthetic transaction data
2. Train machine learning routing models
3. Evaluate candidate processors
4. Select the optimal routing decision


# Example System Output

Example output after running the system:

```
Generating synthetic transaction dataset...
Dataset shape: (1000, 25)

Training routing models...

Model Metrics
Success ROC-AUC: 0.91
Latency RMSE: 18.4
Cost RMSE: 0.07

Evaluating candidate routes...

Top Routes
Processor B | Score: 0.89
Processor A | Score: 0.82
Processor C | Score: 0.71

Selected Route
Processor B
```

The selected processor provides the best balance between **transaction success probability, latency, and routing cost**.

# Research Context

This project investigates the use of machine learning techniques to support **intelligent transaction routing decisions**.

Traditional payment routing systems rely on static rules and manual configurations.
This prototype demonstrates how predictive models can dynamically evaluate routing performance and adapt decisions based on real-time conditions.

The system provides a research framework for studying:

* congestion-aware payment routing
* predictive transaction analytics
* multi-objective optimisation for payment systems



