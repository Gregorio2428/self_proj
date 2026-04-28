import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

print("1. Loading dataset...")
df = pd.read_csv('job_salary_prediction_dataset.csv') 

# 🔥 SPEED HACK 1: Randomly sample 10,000 rows if the dataset is huge
if len(df) > 10000:
    df = df.sample(n=10000, random_state=42)

# Clean data: Drop rows missing values in our specific columns
features = ['job_title', 'education_level', 'industry', 'company_size', 'experience_years', 'skills_count']
df = df.dropna(subset=features + ['salary'])

print("2. Setting up features and target...")
categorical_features = ['job_title', 'education_level', 'industry', 'company_size'] 
numeric_features = ['experience_years', 'skills_count']

X = df[categorical_features + numeric_features]
y = df['salary'] 

print("3. Building the Machine Learning Pipeline...")
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='passthrough'
)

# 🔥 SPEED HACK 2: n_estimators=10 and n_jobs=-1 (uses all CPU cores)
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=10, n_jobs=-1, random_state=42))
])

print("4. Training the model (Super Fast Mode)...")
model_pipeline.fit(X, y)

print("5. Exporting the model...")
joblib.dump(model_pipeline, 'salary_model.pkl')
print("✅ Success! 'salary_model.pkl' has been created.")