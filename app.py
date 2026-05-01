from flask import Flask, render_template, request
import pickle

# Load model & vectorizer
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['job_text']

    # Transform input
    transformed_text = vectorizer.transform([text])

    # Prediction
    prediction = model.predict(transformed_text)[0]

    # Probability
    proba = model.predict_proba(transformed_text)[0]
    fake_prob = proba[1]
    real_prob = proba[0]

    # Result
    if prediction == 1:
        result = f"⚠️ Fake Job ({fake_prob*100:.2f}%)"
    else:
        result = f"✅ Real Job ({real_prob*100:.2f}%)"

    return render_template('index.html', prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)