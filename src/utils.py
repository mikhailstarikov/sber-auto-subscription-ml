from pathlib import Path

import joblib
import pandas as pd


def save_model(model, features, save_path: Path):
    """
    Сохраняет модель и список признаков
    
    Parameters:
    -----------
    model : sklearn model
        Обученная модель
    features : list
        Список признаков
    save_path : Path
        Путь для сохранения
    """
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(model, save_path / 'model.pkl')
    joblib.dump(features, save_path / 'features.pkl')
    print(f"✅ Модель и признаки сохранены в {save_path}")

def load_model(model_path: Path):
    """
    Загружает модель и список признаков
    """
    model_path = Path(model_path)
    model = joblib.load(model_path / 'model.pkl')
    features = joblib.load(model_path / 'features.pkl')
    return model, features

def calculate_cr(df: pd.DataFrame, group_by: str) -> pd.DataFrame:
    """
    Рассчитывает CR по указанной группировке
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame с данными
    group_by : str
        Название колонки для группировки
    
    Returns:
    --------
    pd.DataFrame
        DataFrame с volume и cr
    """
    return df.groupby(group_by).agg(
        volume=('session_id', 'count'),
        cr=('target', 'mean')
    ).reset_index().sort_values('cr', ascending=False)

def get_top_sources(df: pd.DataFrame, min_volume: int = 1000) -> pd.DataFrame:
    """
    Возвращает топ источников по CR с фильтром по минимальному объёму
    """
    return calculate_cr(df, 'utm_source').query(f'volume >= {min_volume}')