import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.impute import SimpleImputer

# Generate synthetic wine quality data
np.random.seed(42)
n_samples = 150
data = {
    'fixed acidity': np.random.uniform(4, 16, n_samples),
    'volatile acidity': np.random.uniform(0.1, 1.6, n_samples),
    'citric acid': np.random.uniform(0, 1, n_samples),
    'residual sugar': np.random.uniform(1, 16, n_samples),
    'chlorides': np.random.uniform(0.01, 0.6, n_samples),
    'free sulfur dioxide': np.random.uniform(1, 72, n_samples),
    'total sulfur dioxide': np.random.uniform(6, 290, n_samples),
    'density': np.random.uniform(0.98, 1.01, n_samples),
    'pH': np.random.uniform(2.7, 4, n_samples),
    'sulphates': np.random.uniform(0.2, 1.1, n_samples),
    'alcohol': np.random.uniform(8, 15, n_samples),
    'quality': np.random.randint(3, 9, n_samples)  # Quality scores from 3 to 8
}
df = pd.DataFrame(data)

# Data preprocessing
X = df.drop('quality', axis=1)
y = df['quality']

# Handle missing values (if any) using imputation
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Define models
models = {
    'Random Forest': RandomForestClassifier(random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'AdaBoost': AdaBoostClassifier(random_state=42)
}

# Train and evaluate models
results = {}
for name, model in models.items():
    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    results[name] = cv_scores.mean()

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Evaluate performance
    accuracy = accuracy_score(y_test, y_pred)
    print(f'{name} Accuracy: {accuracy:.4f}')
    print(f'{name} Classification Report:\n{classification_report(y_test, y_pred, zero_division=0)}')
    print(f'{name} Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}')

# Feature Importance (Random Forest)
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
importances = rf_model.feature_importances_
feature_names = df.drop('quality', axis=1).columns
feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feature_importance_df = feature_importance_df.sort_values('Importance', ascending=False)

# Plot feature importance
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance_df)
plt.title('Random Forest - Feature Importance')
plt.tight_layout()
plt.show()

# Model Comparison
print("\nModel Comparison (Cross-Validation Accuracy):")
for name, score in results.items():
    print(f'{name}: {score:.4f}')