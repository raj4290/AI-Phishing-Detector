from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():

    result = ""
    score = 0

    if request.method == "POST":

        email_text = request.form["email"]

        transformed_email = vectorizer.transform([email_text])

        prediction = model.predict(transformed_email)[0]

        if prediction == 1:
            result = "🚨 PHISHING EMAIL DETECTED"
            score = 85
        else:
            result = "✅ SAFE EMAIL"
            score = 10

    return render_template(
        "index.html",
        result=result,
        score=score
    )

if __name__ == "__main__":
    app.run(debug=True, port=5002)