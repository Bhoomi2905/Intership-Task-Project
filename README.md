Task 1=

# House Price Prediction using Linear Regression :-

This project predicts house prices using **Machine Learning (Linear Regression)** based on the **Boston Housing Dataset**.

## 📌 Project Objective
To build a machine learning model that can predict house prices based on various features such as crime rate, number of rooms, distance from city centers, etc.


## Dataset
- **Name:** Boston Housing Dataset  
- **Rows:** 506  
- **Columns:** 14  
- **Target Variable:** `medv` (Median value of owner-occupied homes)

## Technologies Used
- Python  
- Pandas  
- NumPy  
- Matplotlib  
- Scikit-learn  

##  Steps Performed
1. Loaded the dataset from CSV file  
2. Performed data exploration (head, info, missing values)  
3. Visualized target variable distribution  
4. Split features and target variable  
5. Applied data normalization using StandardScaler  
6. Split data into training and testing sets  
7. Trained Linear Regression model  
8. Evaluated model using Mean Squared Error (MSE) and R² Score  
9. Compared actual vs predicted prices  
10. Visualized results using graphs  

## Model Evaluation
- **Mean Squared Error (MSE):** ~24.29  
- **R² Score:** ~0.66  

The model explains around **66% of the variance** in house prices, which is a good result for a beginner-level regression project.


## Output
- Histogram of house price distribution  
- Scatter plot of Actual vs Predicted house prices  
- Sample predictions printed in console  

##  How to Run the Project
1. Clone the repository  
2. Make sure `BostonHousing.csv` is in the same folder  
3. Install required libraries:
   ```bash
   pip install pandas matplotlib scikit-learn


Task 2 =
#  Iris Flower Classification using KNN :- 

This project demonstrates Iris flower classification using the **K-Nearest Neighbors (KNN)** algorithm in Python.


##  Project Description
The objective of this project is to classify Iris flowers into three species based on their physical features using machine learning.

### Flower Species:
- Iris-setosa  
- Iris-versicolor  
- Iris-virginica  

## Dataset Information
- Dataset Name: Iris Dataset (CSV format)
- File: `iris.csv`
- Location: `data/` folder

### Features Used:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

### Target:
- Species


## 🛠 Technologies & Libraries
- Python
- Pandas
- Matplotlib
- Scikit-learn


## 🔄 Steps Involved

1. Load the Iris dataset from CSV file
2. Assign column names to the dataset
3. Perform data visualization using scatter plots and histograms
4. Split the dataset into training and testing sets
5. Train the K-Nearest Neighbors (KNN) model
6. Predict species on test data
7. Evaluate the model using accuracy score and confusion matrix

---

## 🤖 Model Used

- Algorithm: **K-Nearest Neighbors (KNN)**
- Library: `sklearn.neighbors`
- Number of Neighbors: `k = 3`
- Input Features:
  - Sepal Length
  - Sepal Width
  - Petal Length
  - Petal Width
  
- Output:
  - Iris flower species

## 📊 Model Evaluation

The model is evaluated using:
- **Accuracy Score** – to measure overall correctness
- **Confusion Matrix** – to analyze class-wise predictions

These metrics help understand how well the model classifies each Iris species.

## 📈 Output

- Scatter plot: Petal Length vs Petal Width
- Histograms of all Iris features
- Species-wise petal length distribution
- Printed accuracy score
- Confusion matrix displayed in console


