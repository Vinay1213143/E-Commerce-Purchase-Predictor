# 🛒 E-Commerce Purchase Predictor using Machine Learning

## 📌 Project Overview

The **E-Commerce Purchase Predictor** is a Machine Learning classification project designed to predict whether a customer is likely to purchase a product on an e-commerce website based on their browsing behavior and demographic information.

The system analyzes customer activity and generates a purchase prediction along with its probability percentage.

This project demonstrates how Machine Learning can help e-commerce businesses understand customer behavior, improve marketing strategies, and personalize user experiences.

## 🎯 Problem Statement

Predict whether a customer will make a purchase based on the following parameters:

- ⏱️ Time Spent on Site (0–100 minutes)
- 📄 Pages Visited (1–10)
- 🌍 Country (USA, India, UK, etc.)
- 🔄 Returning User (Yes/No)

## ✨ Key Features

- 📊 Customer behavior analysis
- 🤖 Random Forest Classification
- 🔄 Numerical and categorical data preprocessing
- 📈 Model evaluation using Accuracy and Classification Report
- 🎯 Purchase prediction (Yes/No)
- 📉 Purchase probability percentage
- ⚙️ Automated preprocessing using Scikit-learn Pipeline

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest Classifier
- OneHotEncoder
- StandardScaler
- Machine Learning

## 📂 Project Structure

```text
E-Commerce-Purchase-Predictor/
│
├── ecommerce_purchase_data.csv
├── ecommerce_purchase_predictor.py
├── README.md
└── requirements.txt
```

## ⚙️ Machine Learning Workflow

1. Load the customer dataset using Pandas.
2. Separate input features and target variable.
3. Preprocess numerical and categorical features.
4. Apply StandardScaler and OneHotEncoder.
5. Split the dataset into training and testing sets.
6. Train the Random Forest Classification model.
7. Evaluate model performance.
8. Predict customer purchase probability.

## 🧠 Algorithm Used

**Random Forest Classifier**

Random Forest is a supervised Machine Learning algorithm that combines multiple decision trees to generate predictions.

It is used here to classify whether a customer is likely to purchase a product.

## 📥 Example Input

| Parameter | Value |
|---|---|
| Time Spent | 45 minutes |
| Pages Visited | 7 |
| Country | USA |
| Returning User | Yes |

## 📤 Example Output

```text
Accuracy: Model Evaluation Result

Purchase Prediction: Yes
Purchase Likelihood: 80%
```

*Note: The probability above is an illustrative example. Actual results depend on the trained model and dataset.*

## 🚀 Installation & Execution

### 1. Clone the Repository

```bash
git clone https://github.com/Vinay1213143/E-Commerce-Purchase-Predictor.git
```

### 2. Navigate to Project Folder

```bash
cd E-Commerce-Purchase-Predictor
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Project

```bash
python ecommerce_purchase_predictor.py
```

## 📦 Requirements

```text
pandas
numpy
scikit-learn
```

## 🎓 Learning Outcomes

- Understanding supervised Machine Learning.
- Working with classification algorithms.
- Data preprocessing and feature encoding.
- Training and evaluating ML models.
- Predicting probabilities using `predict_proba()`.
- Building end-to-end Machine Learning pipelines.

## 🔮 Future Enhancements

- 🌐 Develop an interactive Streamlit web application.
- 📊 Add customer behavior visualization.
- 💾 Integrate a real-world e-commerce dataset.
- 📈 Compare Random Forest with Logistic Regression and SVM.
- 🎨 Create a user-friendly prediction dashboard.

## ⚠️ Dataset Disclaimer

This project uses a sample dataset for educational and demonstration purposes. Predictions should not be treated as guaranteed real-world purchase behavior.

## 👨‍💻 Author

**Vinay Awari**

- GitHub: [Vinay1213143](https://github.com/Vinay1213143)
- LinkedIn: [Vinay Awari](https://linkedin.com/in/vinayawari)

---

⭐ If you find this project useful, consider giving it a star!
