import pickle
from pickle import UnpicklingError

import pandas as pd


def load_pickle_data(file_path):
    """
    Загружает данные из pickle файла
    
    Parameters:
    -----------
    file_path : str
        Путь к pickle файлу
    
    Returns:
    --------
    pd.DataFrame
        Загруженный DataFrame
    """
    print(f"Загрузка файла: {file_path}")
    
    try:
        data = pd.read_pickle(file_path)
    except (FileNotFoundError, UnpicklingError, ValueError, EOFError) as e:
        print(f"⚠️  Ошибка загрузки через pandas: {e}")
        print("Пробуем загрузить через pickle...")
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
        except (UnpicklingError, EOFError, AttributeError, ValueError) as e2:
            print(f"❌ Не удалось загрузить файл: {e2}")
            print("\n💡 Попробуй обновить pandas:")
            print("pip install --upgrade pandas")
            return None
    
    print("✅ Файл успешно загружен!")
    print(f"Размер: {len(data)} строк, {len(data.columns)} колонок")
    print("\nПервые 5 строк:")
    print(data.head())
    print("\nИнформация о типах данных:")
    print(data.info())
    
    return data


def get_data_info(df, table_name=""):
    """
    Выводит подробную информацию о DataFrame
    """
    print(f"\n{'=' * 60}")
    print(f"ИНФОРМАЦИЯ О ТАБЛИЦЕ: {table_name}")
    print(f"{'=' * 60}")
    print(f"Размерность: {df.shape[0]} строк × {df.shape[1]} колонок")
    print("\nНазвания колонок:")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i}. {col}")

    print("\nТипы данных:")
    print(df.dtypes)

    print("\nКоличество пропусков:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({"count": missing, "percent": missing_pct})
    print(missing_df[missing_df["count"] > 0])

    print("\nБазовая статистика:")
    print(df.describe())
