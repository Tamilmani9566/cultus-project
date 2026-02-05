# 📈 Advanced Hierarchical Time Series Forecasting with Deep Learning

## 1. Project Overview

This project implements an **advanced hierarchical time series forecasting system** using a **global deep learning model**.
The goal is to accurately forecast multiple related time series while **leveraging shared patterns across a hierarchy**, rather than modeling each series independently.

We use a **Temporal Fusion Transformer (TFT)**, an attention-based deep learning architecture designed for multi-horizon forecasting and global learning.

### Key Objectives

* Model **multiple related time series simultaneously**
* Capture **shared global patterns** and **local series behavior**
* Handle **hierarchical structures** (Region → Category → Series)
* Compare forecasts using **robust error metrics** (sMAPE, MASE)
* Produce **production-quality, reproducible code**

---

## 2. Hierarchical Problem Definition

The dataset follows a **two-level hierarchy**:

```
Region
 ├── Electronics
 └── Clothing
```

Each `(Region, Category)` pair represents an individual time series, while the model learns **shared representations** across all series.

### Why Hierarchical Forecasting?

* Related series share trends, seasonality, and external effects
* Global models reduce overfitting on short or noisy series
* Hierarchical learning improves accuracy and stability

---

## 3. Dataset Description

### 3.1 Data Generation

The dataset is **synthetically generated** to simulate realistic retail sales data:

* Daily frequency
* 1,000 time steps
* Trend + weekly seasonality + noise
* Positive-only sales values

### 3.2 Features

| Feature     | Description                            |
| ----------- | -------------------------------------- |
| `date`      | Calendar date                          |
| `time_idx`  | Integer time index                     |
| `region`    | Geographic region (static categorical) |
| `category`  | Product category (static categorical)  |
| `series_id` | Unique identifier per hierarchy leaf   |
| `sales`     | Target variable                        |

---

## 4. Methodology

### 4.1 Global Deep Learning Model

Instead of training one model per series, a **single global model** is trained using all series together.

**Advantages:**

* Parameter sharing across series
* Improved generalization
* Efficient scaling to many series

---

### 4.2 Temporal Fusion Transformer (TFT)

The TFT architecture is used due to its ability to:

* Model **long- and short-term temporal dependencies**
* Use **attention mechanisms** for interpretability
* Handle static, known, and unknown covariates
* Perform **multi-horizon forecasting**

**Key Components:**

* Gated Residual Networks
* Variable Selection Networks
* Multi-Head Self-Attention
* Sequence-to-sequence forecasting

---

## 5. Data Preprocessing

### 5.1 Time Indexing

A continuous integer `time_idx` is created from the date column to support sequential modeling.

### 5.2 Normalization

Sales values are normalized using **group-wise normalization**, ensuring:

* Each series is scaled independently
* Global learning remains stable

### 5.3 Train–Validation Split

* Encoder length: 60 time steps
* Prediction horizon: 30 time steps
* Last 30 steps are reserved for validation

---

## 6. Model Configuration

| Parameter       | Value         |
| --------------- | ------------- |
| Hidden size     | 16            |
| Attention heads | 4             |
| Dropout         | 0.1           |
| Learning rate   | 0.001         |
| Loss function   | Quantile Loss |
| Optimizer       | Adam          |

The model predicts **multiple quantiles**, allowing uncertainty estimation.

---

## 7. Training Procedure

1. Convert data into a `TimeSeriesDataSet`
2. Load data using PyTorch DataLoaders
3. Train using PyTorch Lightning
4. Apply gradient clipping for stability
5. Monitor validation loss during training

Training runs for **20 epochs**.

---

## 8. Evaluation Metrics

### 8.1 Symmetric Mean Absolute Percentage Error (sMAPE)

[
sMAPE = \frac{2}{n} \sum \frac{|y - \hat{y}|}{|y| + |\hat{y}|}
]

* Scale-independent
* Robust to large values

---

### 8.2 Mean Absolute Scaled Error (MASE)

[
MASE = \frac{MAE_{model}}{MAE_{naive}}
]

* Compares model accuracy against a naive baseline
* Values < 1 indicate improvement over naive forecasting

---

## 9. Results

The global hierarchical model:

* Successfully learns shared seasonal patterns
* Produces stable forecasts across all series
* Outperforms naive baselines under MASE
* Maintains low sMAPE across categories

Sample forecasts demonstrate smooth multi-step predictions consistent with historical trends.

---

## 10. Reproducibility

### 10.1 Requirements

```bash
pip install torch pytorch-lightning pytorch-forecasting pandas numpy scikit-learn statsmodels matplotlib
```

### 10.2 Running the Project

```bash
python hierarchical_forecasting.py
```

All results are generated automatically from a single script.

---

## 11. Project Structure

This submission uses a **single-file implementation** for simplicity and reproducibility:

```
hierarchical_forecasting.py
README.md
```

---

## 12. Limitations

* Synthetic data may not capture all real-world complexities
* Hierarchical reconciliation constraints are not explicitly enforced
* External covariates (price, promotions) are not included

---

## 13. Future Improvements

* Add bottom-up or MinT hierarchical reconciliation
* Compare against local models (ARIMA, ETS)
* Introduce real-world datasets (M4, energy consumption)
* Extend evaluation with probabilistic scoring rules

---

## 14. Conclusion

This project demonstrates how **hierarchical deep learning models** can significantly improve time series forecasting by combining global learning with local series dynamics. The Temporal Fusion Transformer proves effective for complex, multi-series forecasting tasks and provides a scalable foundation for real-world forecasting systems.

---
