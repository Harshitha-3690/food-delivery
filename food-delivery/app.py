from flask import Flask, request, jsonify, render_template
import pickle
import pandas as pd
import numpy as np
from geopy.distance import geodesic
import os

# Initialize Flask app
app = Flask(__name__, template_folder='templates')  # Ensure templates folder is set

# Path to the trained model
MODEL_PATH = "delivery_time_predictor.pkl"  # Update if needed

# Load the trained model
model = None
if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
else:
    print(f"❌ Model file not found: {MODEL_PATH}")

@app.route('/')
def home():
    """Render the home page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Predict delivery time based on user input."""
    try:
        # Support both JSON & Form data input
        if request.is_json:
            data = request.get_json()
        else:
            data = request.form

        # Validate input
        if 'pickup' not in data or 'dropoff' not in data:
            return jsonify({"error": "Missing 'pickup' or 'dropoff' data"}), 400

        # Extract pickup and dropoff coordinates
        pickup = data.get('pickup')
        dropoff = data.get('dropoff')

        # Ensure data is in the correct format
        if isinstance(pickup, str):
            pickup = list(map(float, pickup.split(',')))  # Convert string to list of floats
        if isinstance(dropoff, str):
            dropoff = list(map(float, dropoff.split(',')))

        if not isinstance(pickup, list) or not isinstance(dropoff, list) or len(pickup) != 2 or len(dropoff) != 2:
            return jsonify({"error": "Invalid format for 'pickup' or 'dropoff'. Expected [lat, long]"}), 400

        # Convert to tuples
        pickup = tuple(pickup)
        dropoff = tuple(dropoff)

        # Compute distance in km
        distance = geodesic(pickup, dropoff).km  

        # Convert to DataFrame for prediction
        input_data = pd.DataFrame([[distance]], columns=['distance'])

        # Ensure model is loaded before prediction
        if model is None:
            return jsonify({"error": "Model not loaded. Please check the server logs."}), 500

        # Make prediction
        prediction = model.predict(input_data)[0]

        return jsonify({"estimated_delivery_time": prediction})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
