import joblib

def predict_condition(temp, vibration, pressure):
    model = joblib.load('model.pkl')

    prediction = model.predict([[temp, vibration, pressure]])[0]

    if prediction == 0:
        return "Normal ✅"
    elif prediction == 1:
        return "Warning ⚠️"
    else:
        return "Failure ❌"

if __name__ == "__main__":
    temp = float(input("Enter Temperature: "))
    vib = float(input("Enter Vibration: "))
    pres = float(input("Enter Pressure: "))

    result = predict_condition(temp, vib, pres)
    print("Machine Status:", result)
