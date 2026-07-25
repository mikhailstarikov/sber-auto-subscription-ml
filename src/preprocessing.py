
import pandas as pd


def create_target_variable(hits_df: pd.DataFrame) -> pd.DataFrame:
    """
    Создаёт целевую переменную из таблицы hits
    
    Parameters:
    -----------
    hits_df : pd.DataFrame
        DataFrame с событиями
    
    Returns:
    --------
    pd.DataFrame
        DataFrame с session_id и target
    """
    target_actions = [
        'sub_car_claim_click', 'sub_car_claim_submit_click',
        'sub_open_dialog_click', 'sub_custom_question_submit_click',
        'sub_call_number_click', 'sub_callback_submit_click',
        'sub_submit_success', 'sub_car_request_submit_click'
    ]
    
    hits_df = hits_df.copy()
    hits_df['is_target'] = hits_df['event_action'].isin(target_actions).astype(int)
    
    session_targets = hits_df.groupby('session_id')['is_target'].max().reset_index()
    session_targets.rename(columns={'is_target': 'target'}, inplace=True)
    
    return session_targets

def create_behavioral_features(hits_df: pd.DataFrame) -> pd.DataFrame:
    """
    Создаёт поведенческие признаки из таблицы hits
    
    Parameters:
    -----------
    hits_df : pd.DataFrame
        DataFrame с событиями
    
    Returns:
    --------
    pd.DataFrame
        DataFrame с признаками по session_id
    """
    hits_df = hits_df.copy()
    
    # Количество событий в сессии
    hits_count = hits_df.groupby('session_id').size().reset_index(name='hits_count')
    
    # Количество уникальных страниц
    unique_pages = hits_df.groupby('session_id')['hit_page_path'].nunique().reset_index(name='unique_pages')
    
    # Флаг: смотрел ли автомобили
    car_views = hits_df[hits_df['hit_page_path'].str.contains('cars/', na=False)].groupby('session_id').size().reset_index(name='car_views')
    car_views['is_car_viewed'] = 1
    car_views = car_views[['session_id', 'is_car_viewed']]
    
    # Объединяем все признаки
    features_df = hits_count.merge(unique_pages, on='session_id', how='left')
    features_df = features_df.merge(car_views, on='session_id', how='left')
    features_df['is_car_viewed'] = features_df['is_car_viewed'].fillna(0).astype(int)
    
    return features_df

def create_session_features(sessions_df: pd.DataFrame) -> pd.DataFrame:
    """
    Создаёт признаки из таблицы sessions
    
    Parameters:
    -----------
    sessions_df : pd.DataFrame
        DataFrame с сессиями
    
    Returns:
    --------
    pd.DataFrame
        DataFrame с признаками
    """
    df = sessions_df.copy()
    
    # Бинарные признаки
    df['is_mobile'] = (df['device_category'] == 'mobile').astype(int)
    df['is_organic'] = df['utm_medium'].isin(['organic', 'referral', '(none)']).astype(int)
    df['is_moscow_spb'] = df['geo_city'].isin(['Moscow', 'Saint Petersburg']).astype(int)
    
    # День недели
    df['visit_date'] = pd.to_datetime(df['visit_date'])
    df['day_of_week'] = df['visit_date'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Номер визита
    df['visit_number'] = df['visit_number'].fillna(1).astype(int)
    
    return df

def prepare_ml_dataset(sessions_df: pd.DataFrame, hits_df: pd.DataFrame) -> pd.DataFrame:
    """
    Полный пайплайн подготовки данных для ML
    
    Parameters:
    -----------
    sessions_df : pd.DataFrame
        DataFrame с сессиями
    hits_df : pd.DataFrame
        DataFrame с событиями
    
    Returns:
    --------
    pd.DataFrame
        Готовый DataFrame для обучения модели
    """
    # Создаём target
    session_targets = create_target_variable(hits_df)
    
    # Создаём поведенческие признаки
    behavioral_features = create_behavioral_features(hits_df)
    
    # Создаём признаки из sessions
    sessions_features = create_session_features(sessions_df)
    
    # Объединяем всё
    df = sessions_features.merge(session_targets, on='session_id', how='left')
    df = df.merge(behavioral_features, on='session_id', how='left')
    
    # Заполняем пропуски
    df['target'] = df['target'].fillna(0).astype(int)
    df['hits_count'] = df['hits_count'].fillna(0).astype(int)
    df['unique_pages'] = df['unique_pages'].fillna(0).astype(int)
    df['is_car_viewed'] = df['is_car_viewed'].fillna(0).astype(int)
    
    return df