import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load dataset
df = pd.read_csv(r'C:\Users\vinay\OneDrive\Desktop\ThinkQuotient Generative AI\ML\ecommerce_purchase_data.csv')

X = df.drop('Purchased', axis=1)
y = df['Purchased'].map({'Yes': 1, 'No': 0})

# 2. Define numeric and categorical features
numeric_features = ['Time_Spent_Minutes', 'Pages_Visited']
categorical_features = ['Country', 'Is_Returning_User']

# 3. Build preprocessing and model pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
    ]
)

model = Pipeline(
    steps=[
        ('preprocessor', preprocessor),
        (
            'classifier',
            RandomForestClassifier(n_estimators=100, random_state=42),
        ),
    ]
)

# 4. Train-test split & training
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model.fit(X_train, y_train)

# 5. Evaluate model
y_pred = model.predict(X_test)
print(f'Accuracy: {accuracy_score(y_test, y_pred):.2%}')
print('\nClassification Report:\n', classification_report(y_test, y_pred))


# 6. Prediction helper function
def predict_purchase(time_spent, pages_visited, country, is_returning):
  input_data = pd.DataFrame([{
      'Time_Spent_Minutes': time_spent,
      'Pages_Visited': pages_visited,
      'Country': country,
      'Is_Returning_User': is_returning,
  }])
  prob = model.predict_proba(input_data)[0][1]
  prediction = 'Yes' if prob >= 0.5 else 'No'
  print(
      f'Purchase Prediction: {prediction} ({prob:.1%} likelihood)'
  )


# Test with example input
predict_purchase(
    time_spent=45, pages_visited=7, country='USA', is_returning='Yes'
)