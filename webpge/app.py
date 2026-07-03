from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import pickle
import json
import os

app = Flask(__name__)

# Load model, scaler and feature columns
MODEL_PATH = '../model.pkl'
SCALER_PATH = '../scaler.pkl'
FEATURES_PATH = '../feature_columns.json'
METADATA_PATH = '../webapp_data.json'

SAMPLE_DATA_PATH = '../sample_data.json'

model = None
scaler = None
feature_columns = None
webapp_data = None
sample_data = None

def load_assets():
    global model, scaler, feature_columns, webapp_data, sample_data
    try:
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
        if os.path.exists(SCALER_PATH):
            with open(SCALER_PATH, 'rb') as f:
                scaler = pickle.load(f)
        if os.path.exists(FEATURES_PATH):
            with open(FEATURES_PATH, 'r') as f:
                feature_columns = json.load(f)
        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, 'r') as f:
                webapp_data = json.load(f)
        if os.path.exists(SAMPLE_DATA_PATH):
            with open(SAMPLE_DATA_PATH, 'r') as f:
                sample_data = json.load(f)
    except Exception as e:
        print(f"Error loading assets: {e}")

@app.route('/')
def index():
    if webapp_data is None:
        load_assets()
    return render_template('index.html', data=webapp_data)

@app.route('/sample', methods=['GET'])
def get_sample():
    if sample_data is None:
        load_assets()
    if sample_data:
        import random
        return jsonify(random.choice(sample_data))
    return jsonify({'error': 'No sample data available'}), 404

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None or feature_columns is None:
        load_assets()
        if model is None:
            return jsonify({'error': 'Model not trained yet. Please run train.py first.'}), 400

    try:
        data = request.json
        area = data.get('area')
        item = data.get('item')
        year = float(data.get('year', 2013))
        rain = float(data.get('rain'))
        pesticides = float(data.get('pesticides'))
        temp = float(data.get('temp'))

        # Prepare input features
        input_dict = {col: 0 for col in feature_columns}
        
        # Numeric features
        input_dict['Year'] = year
        input_dict['average_rain_fall_mm_per_year'] = rain
        input_dict['pesticides_tonnes'] = pesticides
        input_dict['avg_temp'] = temp
        
        # Categorical features
        area_col = f'Country_{area}'
        item_col = f'Item_{item}'
        
        if area_col in input_dict:
            input_dict[area_col] = 1
        if item_col in input_dict:
            input_dict[item_col] = 1

        # Create DataFrame
        input_df = pd.DataFrame([input_dict])[feature_columns]
        
        # Scale
        input_scaled = scaler.transform(input_df)
        
        # Predict
        prediction = model.predict(input_scaled)[0]
        
        return jsonify({
            'prediction': float(prediction),
            'unit': 'hg/ha'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    load_assets()
    app.run(debug=True, port=5000)
