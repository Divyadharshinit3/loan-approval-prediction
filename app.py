import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

model = pickle.load(open("loan_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    Gender = int(request.form["Gender"])
    Married = int(request.form["Married"])
    Dependents = int(request.form["Dependents"])
    Education = int(request.form["Education"])
    Self_Employed = int(request.form["Self_Employed"])
    Credit_History = int(request.form["Credit_History"])

    ApplicantIncome = float(request.form["ApplicantIncome"])
    CoapplicantIncome = float(request.form["CoapplicantIncome"])
    LoanAmount = float(request.form["LoanAmount"])
    Loan_Amount_Term = float(request.form["Loan_Amount_Term"])

    Property_Area = request.form["Property_Area"]

    Property_Area_Semiurban = 1 if Property_Area == "Semiurban" else 0
    Property_Area_Urban = 1 if Property_Area == "Urban" else 0

    Total_Income = ApplicantIncome + CoapplicantIncome
    Loan_Income_Ratio = LoanAmount / Total_Income if Total_Income != 0 else 0

    sample = pd.DataFrame([[ 
        Gender, Married, Dependents, Education, Self_Employed,
        ApplicantIncome, CoapplicantIncome, LoanAmount,
        Loan_Amount_Term, Credit_History,
        Property_Area_Semiurban, Property_Area_Urban,
        Total_Income, Loan_Income_Ratio
    ]], columns=[
        'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
        'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
        'Loan_Amount_Term', 'Credit_History',
        'Property_Area_Semiurban', 'Property_Area_Urban',
        'Total_Income', 'Loan_Income_Ratio'
    ])

    prediction = model.predict(sample)[0]
    probability = model.predict_proba(sample)[0][prediction]

    result = "Approved" if prediction == 1 else "Rejected"

    return render_template(
        "index.html",
        prediction=result,
        probability=round(probability * 100, 2)
    )

if __name__ == "__main__":
    app.run(debug=True)
