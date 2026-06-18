from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load("text.pkl")
tfidf = joblib.load("label.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    news_text = request.form["news"]

    vector = tfidf.transform([news_text])

    prediction = model.predict(vector)[0]

    probability = model.predict_proba(vector)

    confidence = round(max(probability[0]) * 100, 2)

    if prediction == 1:
        result = f"✅ REAL NEWS ({confidence}% confidence)"
    else:
        result = f"❌ FAKE NEWS ({confidence}% confidence)"

    return render_template(
        "index.html",
        prediction_text=result
    )


if __name__ == "__main__":
    app.run(debug=True)