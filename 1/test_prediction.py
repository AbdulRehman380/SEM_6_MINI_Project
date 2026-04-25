import requests
import json
import datetime

def test_climate_prediction():
    # Use a dummy session/login if needed, but the /api/predict route might be protected
    # Let's check app.py to see if it needs a session.
    
    url = "http://127.0.0.1:5000/api/predict"
    payload = {
        "city": "London",
        "lat": 51.5,
        "lng": -0.12,
        "year": 2026,
        "month": 7,
        "day": 15
    }
    
    print(f"Testing prediction for {payload['city']} on {payload['year']}-{payload['month']}-{payload['day']}...")
    
    # We might need to login first if session is required
    session = requests.Session()
    # Check if login is needed: app.py has @app.route("/api/predict")
    # Looking at app.py L287 (estimated position): it might have a session check.
    
    # Create a user and login
    session.post("http://127.0.0.1:5000/api/register", json={"username": "testuser", "password": "password123"})
    session.post("http://127.0.0.1:5000/api/login", json={"username": "testuser", "password": "password123"})
    
    response = session.post(url, json=payload)
    print(f"Status Code: {response.status_code}")
    try:
        data = response.json()
        if response.status_code == 200:
            print("Prediction Success!")
            print(f"Predicted Temp: {data['predicted_temp']:.2f} C")
            print(f"Model Type: {data['model_type']}")
            print(f"Features Used: {len(data['metrics'].get('mae_rf', 0) > 0 and 'Ensemble' or 'Old')}")
            # Check for new telemetry
            print(f"Recent Precipitation: {data.get('recent_precipitation')} mm")
            print(f"Recent Cloud Cover: {data.get('recent_cloud_cover')} %")
            print(f"Recent Solar: {data.get('recent_solar_radiation')} MJ/m2")
        else:
            print(f"Error: {data.get('error')}")
    except Exception as e:
        print(f"Failed to parse response: {e}")
        print(response.text)

if __name__ == "__main__":
    test_climate_prediction()
