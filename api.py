from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.utils import load_model

app = FastAPI(
    title="СберАвтоподписка ML API",
    description="API для предсказания целевого действия пользователя",
    version="1.0.0",
)

# Загрузка модели при старте
MODEL_DIR = Path(__file__).parent
model, features = load_model(MODEL_DIR)


class VisitFeatures(BaseModel):
    is_mobile: int
    is_organic: int
    is_moscow_spb: int
    is_weekend: int
    visit_number: int
    hits_count: int
    unique_pages: int
    is_car_viewed: int


@app.get("/", response_class=HTMLResponse)
async def home():
    """Отдает HTML файл напрямую, без шаблонизаторов"""
    html_file = Path(__file__).parent / "index.html"
    if html_file.exists():
        return HTMLResponse(content=html_file.read_text(encoding="utf-8"))
    return HTMLResponse(
        content="<h1>Файл index.html не найден. Убедитесь, что он лежит в одной папке с api.py</h1>",
        status_code=404,
    )


@app.get("/api/status")
def read_root():
    return {
        "status": "online",
        "message": "СберАвтоподписка Prediction API is running",
        "model_metrics": "ROC-AUC: 0.8140",
    }


@app.post("/predict")
def predict_visit(data: VisitFeatures):
    try:
        # Совместимость с Pydantic v2 и v1
        input_dict = data.model_dump() if hasattr(data, "model_dump") else data.dict()

        # Создаем DataFrame и выстраиваем признаки в том порядке, в котором модель обучалась
        df = pd.DataFrame([input_dict])[features]

        # Делаем предсказание
        prediction = int(model.predict(df)[0])

        return {
            "prediction": prediction,
            "message": "Целевое действие совершено"
            if prediction == 1
            else "Целевое действие не совершено",
        }
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        print(f"Ошибка при предсказании: {e}")
        raise HTTPException(status_code=500, detail=str(e))
