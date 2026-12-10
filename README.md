# California Housing Price Prediction Using Deep Neural Networks

## Project Overview

This project aims to predict median house prices in California
using a Deep Neural Network (DNN). The project includes
Exploratory Data Analysis (EDA), data preprocessing, neural
network development, L2 regularization, hyperparameter tuning
using GridSearchCV, and model performance evaluation.

The objective is to minimize prediction error and improve
the generalization capability of the model.

## Dataset

The California Housing dataset is obtained from Scikit-learn
using `fetch_california_housing()`.

- Total samples: 20,640
- Input features: 8
- Target variable: Median House Value
- Problem type: Regression

### Dataset Features

| Feature | Description |
|---------|-------------|
| MedInc | Median income |
| HouseAge | Median house age |
| AveRooms | Average number of rooms |
| AveBedrms | Average number of bedrooms |
| Population | Block group population |
| AveOccup | Average household occupancy |
| Latitude | Geographical latitude |
| Longitude | Geographical longitude |
| MedHouseVal | Median house value (Target) |

The target variable is expressed in units of $100,000.

## Technologies and Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow
- Keras
- SciKeras
- Jupyter Notebook

## Project Workflow

1. Load California Housing dataset
2. Exploratory Data Analysis (EDA)
3. Data preprocessing
4. Train, validation and test split
5. Feature standardization
6. Neural network development
7. Hyperparameter tuning using GridSearchCV
8. Model training with early stopping
9. Model evaluation
10. House price prediction

## Exploratory Data Analysis (EDA)

The following EDA operations are performed:

- Dataset information and statistical summary
- Missing value analysis
- Duplicate record detection
- Feature distribution analysis
- Target variable distribution
- Correlation matrix and heatmap
- Outlier detection using boxplots
- Median income versus house price analysis
- Geographical distribution of house prices

## Data Preprocessing

- Separate input features and target variable.
- Remove duplicate records, if present.
- Split the dataset into training, validation and testing sets.
- Standardize features using StandardScaler.

### Dataset Split

| Dataset | Percentage |
|---------|------------|
| Training | 64% |
| Validation | 16% |
| Testing | 20% |

## Neural Network Architecture

The initial neural network consists of three hidden layers.

| Layer | Neurons | Activation |
|-------|---------|------------|
| Input Layer | 8 | None |
| Hidden Layer 1 | 128 | ReLU |
| Hidden Layer 2 | 64 | ReLU |
| Hidden Layer 3 | 32 | ReLU |
| Output Layer | 1 | Linear |

L2 regularization is applied to the hidden layers to
control overfitting.

The final architecture is selected using GridSearchCV.

## Hyperparameter Tuning

GridSearchCV with 3-fold cross-validation is used to find
the best combination of hyperparameters.

| Hyperparameter | Search Values |
|----------------|---------------|
| Hidden Layers | 2, 3 |
| Initial Neurons | 64, 128 |
| Optimizer | Adam, RMSprop |
| Learning Rate | 0.001, 0.0001 |
| L2 Regularization | 0.0001, 0.001 |
| Batch Size | 32, 64 |
| Epochs | 50 |
| Cross-Validation | 3 |

- Total hyperparameter combinations: 64
- Total cross-validation fits: 192
- Scoring metric: Negative Mean Squared Error

A Scikit-learn pipeline is used to prevent data leakage
during cross-validation.

## Model Optimization

The following techniques are used to improve model
performance:

- Feature standardization
- Multiple hidden layers
- ReLU activation function
- Adam and RMSprop optimizers
- L2 regularization
- GridSearchCV
- Early stopping

Early stopping monitors validation loss with a patience
of 10 epochs and restores the best model weights.

## Model Evaluation

The model is evaluated using the following metrics:

- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared Score (R²)

## Results

The final results are obtained after training and
hyperparameter optimization.

| Evaluation Metric | Result |
|-------------------|--------|
| Best Cross-Validation MSE | To be updated |
| Training Loss | To be updated |
| Validation Loss | To be updated |
| Test MSE | To be updated |
| Test MAE | To be updated |
| Test RMSE | To be updated |
| R² Score | To be updated |

## Visualizations

The project includes the following visualizations:

- Feature distribution histograms
- Correlation heatmap
- Outlier detection boxplots
- Geographical distribution of house prices
- Training and validation loss curves
- Actual versus predicted house prices
- Residual error distribution

## Repository Structure

```text
California-Housing-Price-Prediction/
│
├── California_housing_Dataset.ipynb
├── requirements.txt
└── README.md
```

## Installation

Install the required Python libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow scikeras jupyter
```

Alternatively, install dependencies using:

```bash
pip install -r requirements.txt
```

## How to Run

1. Clone or download the repository.
2. Install the required dependencies.
3. Launch Jupyter Notebook.

```bash
jupyter notebook
```

4. Open `California_housing_Dataset.ipynb`.
5. Execute all cells sequentially.
6. Analyze the best hyperparameters and model performance.

## Future Improvements

- Bayesian hyperparameter optimization
- Feature engineering
- Comparison with Random Forest and XGBoost
- Experiment with different activation functions
- Deployment using Streamlit or Flask

## Conclusion

This project demonstrates the application of Deep Neural
Networks to a real-world regression problem. Exploratory
data analysis, L2 regularization, early stopping and
hyperparameter optimization are employed to improve
prediction performance and control overfitting.

## Author

**Vinod Kumar Yadav**

M.Tech in Computer Science  
Indian Statistical Institute (ISI), Kolkata

## References

- Scikit-learn: https://scikit-learn.org/
- TensorFlow: https://www.tensorflow.org/
- Keras: https://keras.io/
- SciKeras: https://adriangb.com/scikeras/
