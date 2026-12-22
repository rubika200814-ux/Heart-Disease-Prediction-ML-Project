from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__, template_folder="templates")

# Load trained model
model = pickle.load(open('C:\\Users\\Rubika G\\OneDrive\\Desktop\\ML data\\model\\model.pkl', 'rb'))

# Home page
@app.route('/')
def home():
    return render_template('index.html')


# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get all 13 inputs in correct order
        features = [
            float(request.form['age']),
            float(request.form['sex']),
            float(request.form['cp']),
            float(request.form['trestbps']),
            float(request.form['chol']),
            float(request.form['fbs']),
            float(request.form['restecg']),
            float(request.form['thalach']),
            float(request.form['exang']),
            float(request.form['oldpeak']),
            float(request.form['slope']),
            float(request.form['ca']),
            float(request.form['thal'])
        ]

        # Convert to numpy array
        final_features = np.array([features])

        # Prediction
        prediction = model.predict(final_features)[0]

        return render_template('result.html', prediction=prediction)

    except Exception as e:
        return f"Error: {str(e)}"


# Run app
if __name__ == "__main__":
    app.run(debug=True)