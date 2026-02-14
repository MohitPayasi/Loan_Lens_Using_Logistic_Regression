from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model & preprocessors
model = joblib.load("log_regression.pkl")
scaler = joblib.load("scaler.pkl")
Education_encoder = joblib.load("Education_encoder.pkl")
EmploymentType_encoder = joblib.load("EmploymentType_encoder.pkl")
MaritalStatus_encoder = joblib.load("MaritalStatus_encoder.pkl")
HasMortgage_encoder = joblib.load("HasMortgage_encoder.pkl")
LoanPurpose_encoder = joblib.load("LoanPurpose_encoder.pkl")
HasCoSigner_encoder = joblib.load("HasCoSigner_encoder.pkl")
HasDependents_encoder = joblib.load("HasDependents_encoder.pkl")

THRESHOLD = 0.11

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None

    if request.method == "POST":
        # Numeric inputs
        age = int(request.form["Age"])
        Income = float(request.form["Income"])
        LoanAmount = float(request.form["LoanAmount"])
        CreditScore = float(request.form["CreditScore"])
        MonthsEmployed = float(request.form["MonthsEmployed"])
        NumCreditLines = float(request.form["NumCreditLines"])
        InterestRate = float(request.form["InterestRate"])
        LoanTerm = float(request.form["LoanTerm"])
        DTIRatio = float(request.form["DTIRatio"])

        # Categorical inputs
        
        Education = Education_encoder.transform(
            [request.form["Education"].strip().lower()]
        )[0]

        EmploymentType = EmploymentType_encoder.transform(
            [request.form["EmploymentType"].strip().lower()]
        )[0]

        MaritalStatus = MaritalStatus_encoder.transform(
            [request.form["MaritalStatus"].strip().lower()]
        )[0]

        HasMortgage = HasMortgage_encoder.transform(
            [request.form["HasMortgage"].strip().lower()]
        )[0]

        HasDependents = HasDependents_encoder.transform(
            [request.form["HasDependents"].strip().lower()]
        )[0]

        LoanPurpose = LoanPurpose_encoder.transform(
            [request.form["LoanPurpose"].strip().lower()]
        )[0]

        HasCoSigner = HasCoSigner_encoder.transform(
            [request.form["HasCoSigner"].strip().lower()]
        )[0]


        # Feature order MUST match training data
        features = np.array([[age, Income, LoanAmount, CreditScore, MonthsEmployed,
                              NumCreditLines, InterestRate, LoanTerm, DTIRatio,
                              Education, EmploymentType, MaritalStatus,
                              HasMortgage, HasDependents, LoanPurpose, HasCoSigner]])


        features_scaled = scaler.transform(features)

        prob = model.predict_proba(features_scaled)[0][1]
        prediction = 1 if prob > THRESHOLD else 0

        probability = round(prob, 3)

    return render_template("index.html",
                           prediction=prediction,
                           probability=probability)


if __name__ == "__main__":
    app.run(debug=True)
