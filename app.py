
# ---- ml_model.py ----

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
import json
import os

def generate_data(n_samples=1000):
    np.random.seed(42)
    sqft = np.random.randint(500, 4000, n_samples)
    bedrooms = np.random.randint(1, 6, n_samples)
    bathrooms = np.random.randint(1, 5, n_samples)
    age = np.random.randint(0, 30, n_samples)
    neighborhood_quality = np.random.randint(1, 11, n_samples)
    price = (1000000 +
             5000 * sqft +
             500000 * bedrooms +
             300000 * bathrooms -
             40000 * age +
             1500000 * neighborhood_quality +
             np.random.normal(0, 500000, n_samples))
    df = pd.DataFrame({
        'SquareFootage': sqft,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Age': age,
        'NeighborhoodQuality': neighborhood_quality,
        'Price': price.astype(int)
    })
    return df

def train_model():
    print("Generating data...")
    df = generate_data()
    df.to_csv('housing_data.csv', index=False)
    X = df.drop('Price', axis=1)
    y = df['Price']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    print("Training Multiple Linear Regression Model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        'mae': round(mean_absolute_error(y_test, y_pred), 2),
        'r2': round(r2_score(y_test, y_pred), 4)
    }
    print(f"Model Trained. R2: {metrics['r2']}, MAE: {metrics['mae']}")
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    summary = {
        'metrics': metrics,
        'correlation': df.corr()['Price'].to_dict(),
        'avg_price': int(df['Price'].mean()),
        'avg_price_by_quality': df.groupby(
            'NeighborhoodQuality')['Price'].mean().to_dict(),
        'samples': len(df)
    }
    with open('model_info.json', 'w') as f:
        json.dump(summary, f)
    print("Model and data saved successfully.")

if _name_ == "_main_":
    train_model()


# ---- app.py ----

from flask import Flask, render_template, request, jsonify
import pickle
import json
import os

app = Flask(_name_)

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('model_info.json') as f:
    model_info = json.load(f)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        features = [
            float(data['sqft']),
            int(data['bedrooms']),
            int(data['bathrooms']),
            int(data['age']),
            int(data['quality'])
        ]
        prediction = model.predict([features])[0]
        return jsonify({'prediction': round(prediction, 2)})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/data-summary', methods=['GET'])
def data_summary():
    return jsonify(model_info)

if _name_ == '_main_':
    app.run(debug=True, port=5000)
