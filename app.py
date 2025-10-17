from flask import Flask, render_template, request
import numpy as np
import pickle

with open('bcd.pkl', 'rb') as f:
    data = pickle.load(f)
    model = data['model']
    scaler = data['scaler']

app = Flask(__name__)
feature_names = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean',
    'compactness_mean', 'concavity_mean', 'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
    'compactness_se', 'concavity_se', 'concave points_se', 'symmetry_se', 'fractal_dimension_se',
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst', 'smoothness_worst',
    'compactness_worst', 'concavity_worst', 'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        try:
            features = [float(request.form[fname]) for fname in feature_names]
            arr = np.array(features).reshape(1, -1)
            arr_scaled = scaler.transform(arr)
            pred = model.predict(arr_scaled)[0]
            prediction = "Malignant (Cancerous)" if pred == 1 else "Benign (Non-cancerous)"
        except Exception as e:
            prediction = f"Error: {str(e)}"
    return render_template('index.html', prediction=prediction, feature_names=feature_names)

if __name__ == '__main__':
    app.run(debug=True)
