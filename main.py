import pickle
from pathlib import Path

from src.data_loader import load_pickle_data
from src.eda import (
    basic_eda_hits,
    basic_eda_sessions,
    clean_hits_data,
    clean_sessions_data,
)


def main():
    print(" АНАЛИЗ СБЕРАВТОПОДПИСКА")
    print("=" * 60)

    # Пути к данным
    data_dir = Path("data/raw")

    # Загружаем данные 
    print("\n📂 Загрузка данных...")
    sessions_df = load_pickle_data(data_dir / "ga_sessions.pkl")
    hits_df = load_pickle_data(data_dir / "ga_hits-002.pkl")

    # Очищаем данные
    sessions_df = clean_sessions_data(sessions_df)
    hits_df = clean_hits_data(hits_df)

    # Базовый EDA
    basic_eda_sessions(sessions_df)
    basic_eda_hits(hits_df)

    # Сохраняем очищенные данные
    print("\n Сохранение очищенных данных...")
    processed_dir = Path("data/processed")
    processed_dir.mkdir(exist_ok=True)

    with open(processed_dir / "sessions_clean.pkl", "wb") as f:
        pickle.dump(sessions_df, f)
    with open(processed_dir / "hits_clean.pkl", "wb") as f:
        pickle.dump(hits_df, f)

    print("✅ Готово! Данные сохранены в data/processed/")


if __name__ == "__main__":
    main()
