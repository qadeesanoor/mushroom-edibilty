# Mushroom Edibility Prediction

A machine learning project for predicting whether a mushroom is **edible or poisonous** based on its physical characteristics.

The project explores multiple classification algorithms and includes data preprocessing, categorical encoding, feature scaling, SMOTE-based class balancing, model evaluation, and a neural-network-based prediction model.

## Project Overview

Mushroom classification is a binary classification problem where the goal is to determine the class of a mushroom based on its characteristics.

The target classes are:

* Edible
* Poisonous

The project uses mushroom characteristics such as:

* Cap shape
* Cap surface
* Cap color
* Bruises
* Odor
* Gill attachment
* Gill spacing
* Gill size
* Gill color
* Stalk shape
* Stalk root
* Stalk surface
* Stalk color
* Ring number
* Ring type
* Spore print color
* Population
* Habitat

## Machine Learning Workflow

The project follows these major steps:

```text
Dataset
   |
   v
Data Exploration
   |
   v
Data Cleaning
   |
   v
Feature Encoding
   |
   v
Feature Scaling
   |
   v
Train-Test Split
   |
   v
Class Balancing
   |
   v
Model Training
   |
   v
Model Evaluation
   |
   v
Prediction
```

## Dataset

The project uses:

```text
mushrooms.csv
```

The dataset contains categorical mushroom characteristics along with the target class.

The target column is:

```text
class
```

The dataset is explored using Pandas to inspect:

* Shape
* Columns
* Missing values
* Duplicate values
* Class distribution
* Categorical variables
* Numerical variables

## Data Preprocessing

Several preprocessing steps are performed.

### Removing Unnecessary Features

The `veil-type` column is removed during preprocessing.

### Label Encoding

The target class is converted into numerical values using `LabelEncoder`.

### One-Hot Encoding

Categorical input features are converted into numerical features using Pandas `get_dummies()`.

### Feature Scaling

The encoded features are standardized using:

```python
StandardScaler()
```

### Train-Test Split

The data is divided into training and testing sets using:

```text
80% Training
20% Testing
```

with a random state of `42`.

### SMOTE

SMOTE is used to oversample the training data and address class imbalance.

## Models Used

The project experiments with multiple classification algorithms.

### Logistic Regression

```python
LogisticRegression(max_iter=2)
```

Logistic Regression is used as one of the baseline classification models.

### Decision Tree

```python
DecisionTreeClassifier(max_depth=3)
```

A Decision Tree is trained to classify mushrooms based on their characteristics.

### Random Forest

```python
RandomForestClassifier(max_depth=5)
```

Random Forest is also evaluated as an ensemble classification method.

### Neural Network

A neural network is built using TensorFlow/Keras:

```text
Input
  |
Dense Layer - 8 neurons
  |
Dense Layer - 4 neurons
  |
Dense Layer - 1 neuron
  |
Sigmoid Output
```

The network uses:

```text
Optimizer: Adam
Loss: Binary Crossentropy
Metric: Accuracy
Epochs: 5
Batch Size: 64
```

## Model Evaluation

The project evaluates the models using:

* Accuracy
* Confusion Matrix
* Classification Report

These metrics help evaluate how well the models distinguish between edible and poisonous mushrooms.

## Prediction Pipeline

After training, the neural network model is saved as:

```text
mushroom_model.keras
```

The scaler is saved as:

```text
scaler.save
```

The feature column information is saved as:

```text
feature_columns.json
```

These files can be loaded later to make predictions on new mushroom data.

## Example Prediction

A sample mushroom input is provided in the code using characteristics such as:

```text
Cap Shape: Convex
Cap Surface: Smooth
Cap Color: Brown
Bruises: Bruises
Odor: Pungent
Gill Attachment: Free
Gill Spacing: Close
Gill Size: Narrow
Gill Color: Black
```

The trained model processes the input and produces one of the following predictions:

```text
Edible
```

or:

```text
Poisonous
```

## Project Structure

```text
mushroom-edibilty/
│
├── mushrooms.csv
├── 15 LAB_Classification model.ipynb
├── 15 LAB_Classification model.py
└── README.md
```

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Imbalanced-learn
* TensorFlow
* Keras
* Joblib

## Installation

Clone the repository:

```bash
git clone https://github.com/qadeesanoor/mushroom-edibilty.git
```

Move into the project directory:

```bash
cd mushroom-edibilty
```

Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn tensorflow joblib
```

## Running the Project

### Using Python

Run:

```bash
python "15 LAB_Classification model.py"
```

### Using Jupyter Notebook

Open:

```text
15 LAB_Classification model.ipynb
```

Run the notebook cells sequentially to perform:

1. Data exploration
2. Data preprocessing
3. Feature transformation
4. Model training
5. Model evaluation
6. Neural network training
7. Mushroom prediction

## Important Note

This project is intended for educational and machine learning demonstration purposes. Predictions from a machine learning model should not be used as the sole basis for deciding whether a real mushroom is safe to eat.

## Future Improvements

Possible improvements include:

* Hyperparameter tuning.
* Cross-validation.
* Comparing additional classification algorithms.
* Improving neural network architecture.
* Adding a user-friendly prediction interface.
* Deploying the trained model as a web application.
* Adding more detailed model comparison results.
* Saving trained classification models for later use.

