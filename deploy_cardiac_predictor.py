
# Cardiac Arrest Prediction - Deployment Script
import joblib
import pandas as pd

# Load model package
package = joblib.load('cardiac_arrest_prediction_package.joblib')
model = package['model']
scaler = package['scaler']
feature_names = package['feature_names']

def predict_patient_risk(patient_data):
    """Quick prediction function for deployment"""
    if isinstance(patient_data, dict):
        patient_df = pd.DataFrame([patient_data])
    else:
        patient_df = pd.DataFrame(patient_data)
    
    patient_scaled = scaler.transform(patient_df[feature_names])
    risk_probability = model.predict_proba(patient_scaled)[0, 1]
    risk_level = "HIGH" if risk_probability > 0.7 else "MEDIUM" if risk_probability > 0.4 else "LOW"
    
    return {
        'risk_probability': risk_probability,
        'risk_level': risk_level
    }

# Example usage:
# result = predict_patient_risk(patient_data)
