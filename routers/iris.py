from fastapi.routing import APIRouter
from models import RequestIris, Iris
from fastapi import Depends, Request
from sqlmodel import Session
from database import get_db
import joblib

router = APIRouter()

iris_classifier_loaded = joblib.load("saved_models/01.knn_with_iris_dataset.pkl")
iris_encoder_loaded = joblib.load("saved_models/02.iris_label_encoder.pkl")

def make_iris_prediction(estimator, encoder, input_data):
    data = [[
        input_data["SepalLengthCm"],
        input_data["SepalWidthCm"],
        input_data["PetalLengthCm"],
        input_data["PetalWidthCm"]
    ]]
    prediction_raw = estimator.predict(data)
    prediction_real = encoder.inverse_transform(prediction_raw)
    return  prediction_real[0]

# Saving prediction and request to database
def insert_iris(request, prediction, client_ip, db):
    new_iris = Iris(
        sepal_length=request['SepalLengthCm'],
        sepal_width=request['SepalWidthCm'],
        petal_length=request['PetalLengthCm'],
        petal_width=request['PetalWidthCm'],
        prediction=prediction,
        client_ip=client_ip
    )

    with db as session:
        session.add(new_iris)
        session.commit()
        session.refresh(new_iris)

    return new_iris

@router.post("/prediction/iris")
def predict_iris(request: RequestIris, fastapi_req: Request, db: Session = Depends(get_db)):
    prediction = make_iris_prediction(iris_classifier_loaded, iris_encoder_loaded, request.dict())

    db_insert_record = insert_iris(request.dict(), prediction, fastapi_req.client.host, db)
    return {"prediction": prediction, "db_record": db_insert_record}