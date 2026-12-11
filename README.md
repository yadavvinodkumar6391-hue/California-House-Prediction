# California Housing Price Prediction Using Neural Networks

## Overview

This project implements a feedforward artificial neural network (ANN) to predict median house values in California census block groups. It combines exploratory data analysis, feature standardization, manually selected hyperparameters, L2 regularization, and adaptive learning rate scheduling using TensorFlow/Keras. No Grid Search or Random Search is used.

## Dataset

The California Housing dataset is loaded using `sklearn.datasets.fetch_california_housing`. It is derived from the 1990 U.S. census and contains 20,640 observations, eight numerical input features, and one regression target.

| Feature | Description |
|---|---|
| MedInc | Median income |
| HouseAge | Median house age |
| AveRooms | Average rooms per household |
| AveBedrms | Average bedrooms per household |
| Population | Block group population |
| AveOccup | Average household occupancy |
| Latitude | Geographic latitude |
| Longitude | Geographic longitude |
| MedHouseVal | Target: median house value in units of $100,000 |

[Run the notebook in Google Colab](https://colab.research.google.com/drive/18ltIiCaWI09jwcVvkx6B3W8hlDryV-B6?usp=sharing)
## Methodology

1. Load and inspect the dataset, including missing values and duplicate records (none were found).
2. Perform exploratory data analysis using histograms, box plots, a correlation heatmap, income-versus-price scatter plots, and geographical price visualization.
3. Split the dataset into training, validation, and test sets.
4. Fit `StandardScaler` on the training features and transform validation and test features using the same scaler to avoid data leakage.
5. Train a fully connected neural network using Adam, L2 regularization, early stopping, and learning rate reduction.
6. Evaluate predictions on the held-out test set and visualize actual versus predicted values and residual errors.

### Data split

| Set | Samples | Approximate share |
|---|---:|---:|
| Training | 13,209 | 64% |
| Validation | 3,303 | 16% |
| Test | 4,128 | 20% |

## Neural Network Architecture

```text
Input (8 features)
    ↓
Dense (256, ReLU)
    ↓
Dense (128, ReLU)
    ↓
Dense (64, ReLU)
    ↓
Dense (32, ReLU)
    ↓
Dense (1, Linear)
```

The hidden layers use He normal initialization and L2 kernel regularization. The linear output produces a continuous house-value prediction. The model has 45,569 trainable parameters.

### Hyperparameters

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| L2 coefficient | 0.00001 |
| Batch size | 32 |
| Maximum epochs | 300 |
| Loss function | Mean squared error (MSE) |
| Early stopping patience | 25 epochs |
| Restore best weights | True |
| Learning rate reduction patience | 8 epochs |
| Learning rate reduction factor | 0.5 |
| Minimum learning rate | 0.000001 |
| Callback monitor | Validation loss |
| Random seed | 42 |

## Results

The saved notebook records training through epoch 82 and the following held-out test results:

| Metric | Value |
|---|---:|
| Mean squared error (MSE) | 0.278324 |
| Mean absolute error (MAE) | 0.348560 |
| Root mean squared error (RMSE) | 0.527564 |
| R² score | 0.787606 |
| Test loss (MSE + L2 penalty) | 0.289589 |
| Minimum training loss | 0.163368 |
| Minimum validation loss | 0.302580 |

The model explains approximately 78.76% of the variance in the held-out target values. The MAE corresponds to approximately $34,856 and the RMSE to approximately $52,756 in the dataset's original dollar units. These are historical housing values, not current market estimates.

The notebook includes training and validation loss curves, an actual-versus-predicted scatter plot, and a residual error distribution.

## Technologies Used

- Python
- TensorFlow / Keras
- Scikit-learn
- NumPy and Pandas
- Matplotlib and Seaborn
- Jupyter Notebook

## Installation and Usage

Install the required libraries:

```bash
pip install tensorflow scikit-learn numpy pandas matplotlib seaborn notebook
```

Launch the notebook:

```bash
jupyter notebook "california_house_prediction (3).ipynb"
```

Run all cells in order. Internet access may be required on the first run to download the dataset. Training results may vary with software versions and hardware.

## Project Structure

```text
.
├── california_house_prediction (3).ipynb
└── README.md
```

## Limitations and Future Scope

- The dataset reflects historical census data rather than current housing prices.
- The manually chosen architecture is not established as globally optimal.
- Future work could compare the ANN with linear regression and tree-based models, investigate spatial validation, and save the trained model and scaler for inference.

## Reference

- [Scikit-learn California Housing dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)
- Pace, R. Kelley and Ronald Barry. *Sparse Spatial Autoregressions*. Statistics & Probability Letters, 33 (1997), 291–297.
