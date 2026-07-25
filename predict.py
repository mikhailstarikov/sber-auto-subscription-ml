import joblib
import pandas as pd

# Загрузка модели и списка признаков
MODEL_PATH = "model.pkl"
FEATURES_PATH = "features.pkl"

model = joblib.load(MODEL_PATH)
features = joblib.load(FEATURES_PATH)


def predict_visit(data: dict) -> int:
    """
    Предсказывает вероятность целевого действия для визита.

    Parameters:
    -----------
    data : dict
        Словарь с признаками визита.
        Обязательные ключи: is_mobile, is_organic, is_moscow_spb,
        is_weekend, visit_number, hits_count, unique_pages, is_car_viewed.

    Returns:
    --------
    int
        1 - если пользователь совершит целевое действие, 0 - если нет.
    """
    df = pd.DataFrame([data])

    # Проверяем наличие всех необходимых признаков
    for feature in features:
        if feature not in df.columns:
            raise ValueError(f"Отсутствует обязательный признак: {feature}")

    # Выбираем только нужные признаки в правильном порядке
    X = df[features]

    # Делаем предсказание
    prediction = model.predict(X)[0]
    return int(prediction)


if __name__ == "__main__":
    # Пример использования скрипта
    # Сценарий 1: Мобильный пользователь, органический трафик, смотрел машины
    test_visit_1 = {
        "is_mobile": 1,
        "is_organic": 1,
        "is_moscow_spb": 1,
        "is_weekend": 0,
        "visit_number": 1,
        "hits_count": 15,
        "unique_pages": 8,
        "is_car_viewed": 1,
    }

    # Сценарий 2: Десктоп, платный трафик, не смотрел машины, мало кликов
    test_visit_2 = {
        "is_mobile": 0,
        "is_organic": 0,
        "is_moscow_spb": 0,
        "is_weekend": 1,
        "visit_number": 1,
        "hits_count": 2,
        "unique_pages": 1,
        "is_car_viewed": 0,
    }

    print(f"Предсказание для визита 1: {predict_visit(test_visit_1)}")
    print(f"Предсказание для визита 2: {predict_visit(test_visit_2)}")
