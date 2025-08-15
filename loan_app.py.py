import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# Load dataset
df = pd.read_csv(r"C:\Users\yenna\OneDrive\loan_eligibility.LEP.csv")  # Change to your correct CSV path

# Fill missing values (simple approach)
for col in df.columns:
    if df[col].dtype == 'object':  # Categorical
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:  # Numerical
        df[col].fillna(df[col].median(), inplace=True)


# Preprocessing (encode categorical columns)
df_encoded = pd.get_dummies(df, drop_first=True)

# Features & target
X = df_encoded.drop("Loan_Status_Y", axis=1)  # Assuming 'Loan_Status' column is target
y = df_encoded["Loan_Status_Y"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ======== Take input from user ==========
print("\nEnter loan details for prediction:")

# Collect details (these must match dataset feature names)
Gender = input("Gender (Male/Female): ")
Married = input("Married (Yes/No): ")
Dependents = input("Dependents (0/1/2/3+): ")
Education = input("Education (Graduate/Not Graduate): ")
Self_Employed = input("Self_Employed (Yes/No): ")
ApplicantIncome = float(input("ApplicantIncome: "))
CoapplicantIncome = float(input("CoapplicantIncome: "))
LoanAmount = float(input("LoanAmount: "))
Loan_Amount_Term = float(input("Loan_Amount_Term: "))
Credit_History = float(input("Credit_History (1/0): "))
Property_Area = input("Property_Area (Urban/Semiurban/Rural): ")

# Create dataframe from user input
user_data = pd.DataFrame({
    'Gender': [Gender],
    'Married': [Married],
    'Dependents': [Dependents],
    'Education': [Education],
    'Self_Employed': [Self_Employed],
    'ApplicantIncome': [ApplicantIncome],
    'CoapplicantIncome': [CoapplicantIncome],
    'LoanAmount': [LoanAmount],
    'Loan_Amount_Term': [Loan_Amount_Term],
    'Credit_History': [Credit_History],
    'Property_Area': [Property_Area]
})

# Encode the user data like training data
user_encoded = pd.get_dummies(user_data)
user_encoded = user_encoded.reindex(columns=X.columns, fill_value=0)

# Predict
prediction = model.predict(user_encoded)[0]
if prediction == 1:
    print("Loan Status Prediction: Approved ")
else:
    print("Loan Status Prediction: Rejected ")
