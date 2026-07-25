
import pandas as pd


def clean_sessions_data(df):
    """
    Базовая очистка данных sessions
    """
    print("🧹 ОЧИСТКА GA_SESSIONS")
    print("=" * 60)

    # Сохраняем размер до очистки
    original_size = len(df)

    # Удаляем дубликаты по session_id
    df = df.drop_duplicates(subset=["session_id"])
    print(f"Удалено дубликатов: {original_size - len(df)}")

    # Конвертируем даты
    df["visit_date"] = pd.to_datetime(df["visit_date"], errors="coerce")

    # Создаём признак целевого действия (пока placeholder)
    # Потом заполним из ga_hits

    print(f"✅ Очистка завершена. Осталось строк: {len(df)}")
    return df


def clean_hits_data(df):
    """
    Базовая очистка данных hits
    """
    print("\n ОЧИСТКА GA_HITS")
    print("=" * 60)

    original_size = len(df)

    # Удаляем колонку event_value (100% пропусков)
    if "event_value" in df.columns:
        df = df.drop(columns=["event_value"])
        print("Удалена колонка: event_value")

    # Удаляем дубликаты
    df = df.drop_duplicates()
    print(f"Удалено дубликатов: {original_size - len(df)}")

    # Конвертируем даты
    df["hit_date"] = pd.to_datetime(df["hit_date"], errors="coerce")

    print(f"✅ Очистка завершена. Осталось строк: {len(df)}")
    return df


def basic_eda_sessions(df):
    """
    Базовый EDA для sessions
    """
    print("\n📊 БАЗОВЫЙ АНАЛИЗ GA_SESSIONS")
    print("=" * 60)

    print("\n1. ОБЩАЯ СТАТИСТИКА:")
    print(f"   Всего визитов: {len(df):,}")
    print(f"   Уникальных пользователей: {df['client_id'].nunique():,}")
    print(f"   Период данных: {df['visit_date'].min()} - {df['visit_date'].max()}")

    print("\n2. РАСПРЕДЕЛЕНИЕ ПО УСТРОЙСТВАМ:")
    device_dist = df["device_category"].value_counts()
    for device, count in device_dist.items():
        pct = count / len(df) * 100
        print(f"   {device}: {count:,} ({pct:.1f}%)")

    print("\n3. ТОП-5 ИСТОЧНИКОВ ТРАФИКА (utm_source):")
    top_sources = df["utm_source"].value_counts().head(5)
    for source, count in top_sources.items():
        pct = count / len(df) * 100
        print(f"   {source}: {count:,} ({pct:.1f}%)")

    print("\n4. ТОП-5 ГОРОДОВ:")
    top_cities = df["geo_city"].value_counts().head(5)
    for city, count in top_cities.items():
        pct = count / len(df) * 100
        print(f"   {city}: {count:,} ({pct:.1f}%)")


def basic_eda_hits(df):
    """
    Базовый EDA для hits
    """
    print("\n📊 БАЗОВЫЙ АНАЛИЗ GA_HITS")
    print("=" * 60)

    print("\n1. ОБЩАЯ СТАТИСТИКА:")
    print(f"   Всего событий: {len(df):,}")
    print(f"   Уникальных сессий: {df['session_id'].nunique():,}")
    print(f"   Среднее событий на сессию: {len(df) / df['session_id'].nunique():.1f}")

    print("\n2. ТИПЫ СОБЫТИЙ (hit_type):")
    type_dist = df["hit_type"].value_counts()
    for hit_type, count in type_dist.items():
        pct = count / len(df) * 100
        print(f"   {hit_type}: {count:,} ({pct:.1f}%)")

    print("\n3. ТОП-10 СТРАНИЦ (hit_page_path):")
    top_pages = df["hit_page_path"].value_counts().head(10)
    for i, (page, count) in enumerate(top_pages.items(), 1):
        print(f"   {i}. {page[:60]}... : {count:,}")
