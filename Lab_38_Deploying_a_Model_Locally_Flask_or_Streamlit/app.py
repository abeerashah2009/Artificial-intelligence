import joblib
from flask import Flask, jsonify, request

app = Flask(__name__)
model = joblib.load("model.joblib")

@app.route('/')
def home():
    return "Welcome to the Flask Model Deployment!"

@app.route('/predict', methods=['POST'])
def predict():
    payload = request.get_json(silent=True)
    rows = payload.get("data") if isinstance(payload, dict) else None
    valid = (
        isinstance(rows, list) and len(rows) > 0 and
        all(isinstance(r, list) and len(r) == 4 and
            all(isinstance(v, (int, float)) for v in r) for r in rows)
    )
    if not valid:
        return jsonify(error='send {"data": [[4 numbers], ...]}'), 400
    return jsonify(model.predict(rows).tolist())

@app.route('/predict-form', methods=['GET', 'POST'])
def predict_form():
    if request.method == 'POST':
        try:
            values = [float(x) for x in request.form['input_data'].split(',')]
            if len(values) != 4:
                raise ValueError
        except (KeyError, ValueError):
            return "Enter exactly 4 comma-separated numbers", 400
        return f"Prediction: {model.predict([values]).tolist()}"

    return '''
        <form method="post">
            Input Data: <input type="text" name="input_data">
            <input type="submit">
        </form>
    '''

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
