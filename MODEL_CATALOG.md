# Model Catalog - Time Series Forecasting Framework

This document provides a comprehensive overview of all models implemented in the time series forecasting framework. The framework supports both machine learning (ML) and deep learning (DL) models with various target transformations and architectural variations.

## Table of Contents

1. [Model Categories](#model-categories)
2. [Machine Learning Models](#machine-learning-models)
3. [Deep Learning Models](#deep-learning-models)
4. [Target Transformations](#target-transformations)
5. [Model Variations](#model-variations)
6. [Model Naming Convention](#model-naming-convention)

---

## Model Categories

Models are classified into two main categories:

- **Machine Learning (ML) Models**: Traditional statistical and tree-based models that work with tabular features
- **Deep Learning (DL) Models**: Neural network architectures that work with sequential data

---

## Machine Learning Models

### 1. Linear Models

#### 1.1 Linear Regression
- **Description**: Standard linear regression model
- **Use Case**: Baseline model for linear relationships
- **Scaling**: Requires feature scaling

#### 1.2 Ridge Regression
- **Description**: Linear regression with L2 regularization
- **Hyperparameters**: `alpha=1.0`
- **Use Case**: Handles multicollinearity, prevents overfitting

#### 1.3 Lasso Regression
- **Description**: Linear regression with L1 regularization
- **Hyperparameters**: `alpha=0.1`
- **Use Case**: Feature selection through sparsity

#### 1.4 ElasticNet
- **Description**: Combines L1 and L2 regularization
- **Hyperparameters**: `alpha=1.0`, `l1_ratio=0.5`
- **Use Case**: Balance between Ridge and Lasso benefits

### 2. Tree-Based Models

#### 2.1 Random Forest
- **Description**: Ensemble of decision trees
- **Hyperparameters**: `n_estimators=100`, `max_depth=15`, `min_samples_split=5`
- **Use Case**: Captures non-linear patterns, feature interactions

#### 2.2 Gradient Boosting
- **Description**: Sequential ensemble of weak learners
- **Hyperparameters**: `n_estimators=100`, `max_depth=5`, `learning_rate=0.1`
- **Use Case**: Strong predictive performance, handles complex patterns

#### 2.3 XGBoost
- **Description**: Optimized gradient boosting framework
- **Hyperparameters**: `n_estimators=100`, `max_depth=6`, `learning_rate=0.1`
- **Use Case**: High performance, handles missing values

#### 2.4 LightGBM
- **Description**: Fast gradient boosting framework
- **Hyperparameters**: `n_estimators=100`, `max_depth=6`, `learning_rate=0.1`
- **Use Case**: Large datasets, fast training

#### 2.5 Decision Tree
- **Description**: Single decision tree regressor
- **Hyperparameters**: `max_depth=10`, `min_samples_split=10`
- **Use Case**: Interpretable baseline, feature importance

#### 2.6 AdaBoost
- **Description**: Adaptive boosting ensemble
- **Hyperparameters**: `n_estimators=50`, `learning_rate=0.1`
- **Base Estimator**: Decision Tree (`max_depth=5`)
- **Use Case**: Sequential learning from mistakes

### 3. Other ML Models

#### 3.1 Support Vector Regression (SVR)
- **Description**: Support vector machine for regression
- **Hyperparameters**: `kernel='rbf'`, `C=100`, `epsilon=0.1`
- **Use Case**: Non-linear relationships via kernel trick

#### 3.2 K-Nearest Neighbors (KNN)
- **Description**: Instance-based learning
- **Hyperparameters**: `n_neighbors=10`, `weights='distance'`
- **Use Case**: Local pattern recognition

---

## Deep Learning Models

### 1. Recurrent Neural Networks

#### 1.1 LSTM (Long Short-Term Memory)
- **Architecture**: 
  - Two LSTM layers (50 units each)
  - Dropout layers (configurable rate)
  - Dense layers (25 → 1 unit)
  - L2 regularization
- **Sequence Length**: 60 time steps (default)
- **Use Case**: Captures long-term dependencies in sequences

#### 1.2 GRU (Gated Recurrent Unit)
- **Architecture**: Similar to LSTM but with simpler gating mechanism
- **Sequence Length**: 60 time steps (default)
- **Use Case**: Faster training than LSTM, similar performance

#### 1.3 Bidirectional LSTM (BiLSTM)
- **Architecture**: Processes sequences in both forward and backward directions
- **Use Case**: Captures context from both past and future in sequences

### 2. Hybrid Architectures

#### 2.1 CNN-LSTM
- **Architecture**:
  - Conv1D layers (64 → 32 filters)
  - MaxPooling1D
  - LSTM layer (50 units)
  - Dense layers
- **Use Case**: Extracts local patterns (CNN) then processes sequences (LSTM)

#### 2.2 LSTM-GRU Hybrid
- **Architecture**: Parallel branches of LSTM and GRU, concatenated
- **Use Case**: Combines strengths of both architectures

#### 2.3 Attention LSTM
- **Architecture**: LSTM with attention mechanism for interpretable weights
- **Use Case**: Focuses on important time steps, provides interpretability

### 3. Feedforward Networks

#### 3.1 MLP (Multi-Layer Perceptron)
- **Architecture**:
  - Dense layers: 128 → 64 → 32 → 16 → 1
  - BatchNormalization
  - Dropout layers
- **Use Case**: Non-sequential deep learning baseline

#### 3.2 Stacked Dense
- **Architecture**: Multiple dense layers with various configurations
- **Use Case**: Deep feedforward network for tabular data

### 4. Multi-Scale Models

#### 4.1 Multi-Scale LSTM/GRU/CNN-LSTM
- **Architecture**: Processes sequences at multiple time scales simultaneously
- **Variations**:
  - Short sequence: 60 time steps
  - Long sequence: 126 or 252 time steps
- **Use Case**: Captures both short-term and long-term patterns

### 5. Extended Sequence Models

#### 5.1 Long Sequence Models (126, 252)
- **Description**: Standard architectures with extended lookback periods
- **Variations**: LSTM_126, LSTM_252, GRU_126, GRU_252, CNN_LSTM_126, CNN_LSTM_252
- **Use Case**: Longer historical context (6 months, 1 year)

### 6. Wavelet-Based Models

#### 6.1 Wavelet LSTM
- **Description**: LSTM trained on wavelet-decomposed time series
- **Wavelet Types**: 
  - `db1` (Daubechies 1)
  - `sym5` (Symlets 5)
- **Use Case**: Multi-resolution analysis, noise reduction

#### 6.2 Wavelet CNN-LSTM
- **Description**: CNN-LSTM hybrid with wavelet preprocessing
- **Use Case**: Combines wavelet decomposition with CNN-LSTM benefits

---

## Target Transformations

Models can be trained on different target transformations to handle various data characteristics:

### 1. Standard Target (No Prefix)
- **Description**: Original target values
- **Use Case**: Direct price prediction

### 2. D1 (First Difference)
- **Description**: Target is differenced: `y_t = price_t - price_{t-1}`
- **Reconstruction**: `predicted_price = last_price + predicted_diff`
- **Use Case**: Stationary time series, focuses on changes rather than absolute values
- **Models**: `D1_LinearRegression`, `D1_XGBoost`, `D1_LSTM`, etc.

### 3. Log10
- **Description**: Target is log10-transformed: `y_t = log10(price_t)`
- **Reconstruction**: `predicted_price = 10^predicted_log - epsilon`
- **Use Case**: Handles large value ranges, multiplicative relationships
- **Models**: `Log10_LinearRegression`, `Log10_XGBoost`, `Log10_LSTM`, etc.

### 4. Calendar Features
- **Description**: Adds calendar-based features (day of week, month, quarter, etc.)
- **Use Case**: Captures seasonal and cyclical patterns
- **Models**: `Calendar_LinearRegression`, `Calendar_XGBoost`, `Calendar_LSTM`, etc.

### 5. Combined Transformations
- **D1_Log10**: First difference of log10-transformed prices
- **D1_Calendar**: First difference with calendar features
- **Log10_Calendar**: Log10 transformation with calendar features
- **D1_Log10_Calendar**: All three combined

---

## Model Variations

### Version Variants

#### V1 Models
- **Description**: Original architecture versions with different hyperparameters
- **Models**: `LSTM_V1`, `GRU_V1`, `LSTM_GRU_Hybrid_V1`, `BiLSTM_V1`, `CNN_LSTM_V1`, `Attention_LSTM_V1`
- **Use Case**: Comparison with enhanced versions

### Architecture Variants

#### Light Architecture
- **Description**: Reduced complexity for faster training and lower memory usage
- **Use Case**: Resource-constrained environments, faster iteration

---

## Model Naming Convention

The naming convention follows a hierarchical structure:

```
[Transformation]_[BaseModel]_[SequenceLength]_[Variant]
```

### Examples:

1. **`LinearRegression`**: Base linear regression model
2. **`D1_XGBoost`**: XGBoost trained on first-differenced targets
3. **`Log10_LSTM`**: LSTM trained on log10-transformed targets
4. **`Calendar_RandomForest`**: Random Forest with calendar features
5. **`D1_Log10_Calendar_LSTM`**: LSTM with all transformations
6. **`LSTM_126`**: LSTM with 126-day sequence length
7. **`MS_LSTM_252`**: Multi-scale LSTM with 252-day long sequence
8. **`Wavelet_LSTM_db1`**: LSTM with Daubechies 1 wavelet decomposition
9. **`LSTM_V1`**: Version 1 of LSTM architecture

### Prefix Order:
1. `D1_` (if first difference)
2. `Log10_` (if log transformation)
3. `Calendar_` (if calendar features)
4. Base model name
5. Sequence length suffix (e.g., `_126`, `_252`)
6. Variant suffix (e.g., `_V1`)

---

## Model Selection Guidelines

### For Time Series Forecasting:

1. **Start with ML models** for baseline performance and interpretability
2. **Use DL models** when:
   - Sequential patterns are important
   - Large amounts of data are available
   - Complex non-linear relationships exist

3. **Choose target transformations** based on:
   - **D1**: Non-stationary data, focus on changes
   - **Log10**: Wide value ranges, multiplicative patterns
   - **Calendar**: Seasonal/cyclical patterns expected

4. **Select sequence lengths** based on:
   - **60**: Short-term patterns (3 months)
   - **126**: Medium-term patterns (6 months)
   - **252**: Long-term patterns (1 year)

5. **Use multi-scale models** when both short and long-term patterns are important

---

## Model Training Configuration

### Common Hyperparameters:

- **Loss Functions**: Huber (robust to outliers), MSE, Directional Loss
- **Optimizers**: Adam with gradient clipping
- **Regularization**: L2 regularization, Dropout
- **Early Stopping**: Monitors validation loss
- **Learning Rate Scheduling**: Reduces LR on plateau

### Training Features:

- **Walk-forward validation**: Proper time series cross-validation
- **Uncertainty estimation**: Monte Carlo Dropout for confidence intervals
- **Mixed precision training**: GPU acceleration (optional)
- **Stateful LSTM**: Continuous sequence learning (optional)

---

## Summary Statistics

- **Total ML Models**: 12 base models
- **Total DL Models**: 20+ base architectures
- **With Transformations**: 80+ model variants
- **Total Model Variants**: 100+ unique models

This framework provides comprehensive coverage of time series forecasting approaches, from simple linear models to complex multi-scale deep learning architectures, with extensive customization options for different use cases.
