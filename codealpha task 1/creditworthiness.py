import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score


df = pd.read_csv('credit_data.csv')


print("Class distribution in 'creditworthy':")
print(df['creditworthy'].value_counts())
print("-" * 30)


df['debt_to_income'] = df['debts'] / df['income']



X = df[['income', 'debts', 'payment_history', 'debt_to_income']]
y = df['creditworthy']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier()
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"{name}:")
    
    try:
        print("Precision:", precision_score(y_test, y_pred, zero_division=0))
        print("Recall:", recall_score(y_test, y_pred, zero_division=0))
        print("F1-Score:", f1_score(y_test, y_pred, zero_division=0))
        
        if len(set(y_test)) > 1:
            print("ROC-AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:,1]))
        else:
            print("ROC-AUC: Undefined (only one class in test set)")
    except Exception as e:
        print("Metric error:", e)
    print("-" * 30)