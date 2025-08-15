from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model
model = joblib.load("insurance_price_model.joblib")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # Get form data
            age = int(request.form['age'])
            sex = request.form['sex']  # male/female
            bmi = float(request.form['bmi'])
            children = int(request.form['children'])
            smoker = request.form['smoker']  # yes/no
            region = request.form['region']  # region name

            # Encode categorical variables (example encoding)
            sex_encoded = 1 if sex.lower() == "male" else 0
            smoker_encoded = 1 if smoker.lower() == "yes" else 0
            region_mapping = {"southwest": 0, "southeast": 1, "northwest": 2, "northeast": 3}
            region_encoded = region_mapping.get(region.lower(), 0)

            # Create feature array
            features = np.array([[age, sex_encoded, bmi, children, smoker_encoded, region_encoded]])

            # Predict
            prediction = model.predict(features)[0]
            prediction = round(prediction, 2)

            return render_template('result.html', prediction=prediction)

        except Exception as e:
            return f"Error: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True)
