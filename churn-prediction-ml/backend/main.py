from fastapi import FastAPI
import pickle
import numpy as np

app = FastAPI()

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.get("/")
def home():
    return {"message": "Churn Prediction API Running"}

@app.post("/predict")
def predict(data: list):
    data = np.array([data])
    data = scaler.transform(data)

    prediction = model.predict(data)[0]

    return {
        "prediction": int(prediction),
        "result": "Churn" if prediction == 1 else "No Churn"
    }
