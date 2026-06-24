from pathlib import Path
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel
from backend.ml.train import train_model

app = FastAPI()

class TrainRequest(BaseModel):
    filename: str
    target_column: str
    model_name: str
    train_size: float = 0.8
    cat_features: list[str] = []

@app.post("/train")
def train(req: TrainRequest, background_tasks: BackgroundTasks):

    path = Path("data") / req.filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Data file not found")

    background_tasks.add_task(
        train_model,
        req.filename,
        req.target_column,
        req.model_name,
        req.train_size,
        req.cat_features,
    )
    return {"message": "Модель отправлена на обучение"}