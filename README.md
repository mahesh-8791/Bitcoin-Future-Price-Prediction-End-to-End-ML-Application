# ₿ Bitcoin AI: Future Price Prediction & Market Analysis


🌐 **Live Demo:** https://bitcoin-future-price-prediction-end-to-end-ml-application-b4qg.streamlit.app/


An end-to-end Machine Learning project for analyzing Bitcoin market data and predicting future Bitcoin prices and market direction.

The project covers the complete ML workflow starting from raw historical data and exploratory data analysis to model development, evaluation, deployment, and an interactive Streamlit web application.

---

## 🚀 Project Overview

The system uses historical Bitcoin OHLCV data:

- Open
- High
- Low
- Close
- Volume

The data is processed to create technical and statistical features that are used for:

1. Bitcoin price prediction using Regression
2. Bitcoin UP/DOWN prediction using Classification
3. Market pattern exploration using K-Means
4. Dimensionality reduction using PCA
5. Interactive visualization using Plotly
6. Web application development using Streamlit
7. Future Bitcoin price forecasting

---

## 🧠 Concepts Covered

### 1. Python Programming

The project uses Python for the complete Machine Learning pipeline.

Concepts include:

- Variables and data types
- Functions
- Lists and dictionaries
- NumPy arrays
- Pandas DataFrames
- Loops and conditional statements
- File handling
- Modular programming

---

### 2. Data Structures and Algorithms

Basic algorithmic concepts are demonstrated as part of the Machine Learning workflow.

Search strategy concepts covered in the learning component include:

- Breadth First Search (BFS)
- Depth First Search (DFS)
- Uniform Cost Search
- Greedy Best First Search
- A* Search
- Heuristic functions

---

### 3. Statistics and Mathematics

The project applies fundamental mathematical and statistical concepts including:

- Mean
- Standard deviation
- Variance
- Percentage change
- Correlation
- Volatility
- Linear relationships
- Feature scaling
- Basic linear algebra concepts

---

## 📊 Data Preparation and EDA

The Bitcoin dataset is inspected and prepared before model training.

The workflow includes:

- Data loading
- Date conversion
- Missing-value analysis
- Duplicate detection
- Statistical summary
- Data type inspection
- Outlier and range analysis
- Feature engineering
- Time-series visualization

---

## 📈 Exploratory Data Visualization

The project contains several visualizations to understand Bitcoin market behavior.

### Candlestick Visualization

The Streamlit application provides an interactive OHLC candlestick chart.

- 🟩 Green candle → Close > Open
- 🟥 Red candle → Close < Open
- High → highest traded price
- Low → lowest traded price
- Open → opening price
- Close → closing price

The chart helps visualize Bitcoin's price movement over time.

---

## ⚙️ Feature Engineering

Additional features are generated from the raw OHLCV data.

Features include:

- Daily Return
- Price Change
- 7-day Moving Average
- 14-day Moving Average
- 30-day Moving Average
- 90-day Moving Average
- 7-day Volatility
- 30-day Volatility
- High-Low Range
- Open-Close Range
- Volume Change

These features provide the models with information about price movement, trends, volatility, and trading activity.

---

# 🤖 Supervised Learning

## Regression

Regression is used to estimate the next Bitcoin price.

Models explored include:

- Linear Regression
- Random Forest Regression

The final regression model predicts the next-day percentage return and converts it into a predicted Bitcoin price.

### Regression Metrics

Models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

---

## Classification

Classification is used to predict whether Bitcoin's price will move:

- 📈 UP
- 📉 DOWN

The following algorithms were implemented and compared:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

### Classification Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- ROC Curve
- ROC-AUC

The project demonstrates that Bitcoin's short-term direction is difficult to predict reliably and that model performance must be evaluated rather than assumed.

---

# 🔍 Model Evaluation

The project follows a chronological train/validation/test approach because Bitcoin data is time-dependent.

Evaluation includes:

- Training data
- Validation data
- Test data
- Model comparison
- Confusion Matrix
- ROC Curve
- AUC
- Overfitting/underfitting analysis
- Performance visualization

Model selection is based on validation and test performance rather than model complexity.

---

# 🔬 Unsupervised Learning

## K-Means Clustering

K-Means is used to explore different market behavior patterns.

The Elbow Method is used to analyze the appropriate number of clusters.

Features used include:

- Daily Return
- Volatility
- Volume Change

---

## PCA

Principal Component Analysis (PCA) is demonstrated for dimensionality reduction.

The project visualizes the first two principal components and examines explained variance.

---

# 🔮 Future Price Forecasting

The Streamlit application provides future Bitcoin price forecasting.

Users can select:

- 1 day
- 5 days
- 7 days
- 30 days

The application uses recursive forecasting, where each predicted day becomes part of the input for the next prediction.

Because uncertainty increases with the forecasting horizon, longer-term predictions should be interpreted cautiously.

---

# 🌐 Streamlit Web Application

The final project is deployed as an interactive Streamlit application.

The application provides:

### Historical Market Analysis

- Historical date selection
- Open price
- High price
- Low price
- Close price
- Trading volume
- Interactive candlestick chart

### Future Prediction

- Forecast horizon selection
- Next-day predicted price
- UP/DOWN prediction
- Future price table
- Historical vs predicted price chart
- Predicted future candlestick visualization

---

# 🏗️ Project Architecture

```text
Raw Bitcoin Data
       ↓
Data Cleaning
       ↓
Exploratory Data Analysis
       ↓
Feature Engineering
       ↓
Train / Validation / Test
       ↓
       ├───────────────┐
       ↓               ↓
 Regression       Classification
       ↓               ↓
Price Prediction   UP / DOWN
       ↓               ↓
       └───────┬───────┘
               ↓
        Model Evaluation
               ↓
       Save Trained Models
               ↓
          Streamlit App
               ↓
        Interactive Dashboard
               ↓
     Future Bitcoin Forecast
