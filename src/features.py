import pandas as pd


def add_time_features(df):
    """Добавляет временные признаки из pickup_datetime и удаляет исходный столбец.

    Извлекает час и день недели из столбца pickup_datetime, преобразованного в
    datetime. Функция модифицирует DataFrame на месте и возвращает его без
    столбца pickup_datetime.

    Args:
        df (pd.DataFrame): DataFrame со столбцом 'pickup_datetime' типа object/string.

    Returns:
        pd.DataFrame: DataFrame с добавленными столбцами 'hour' (0-23) и
            'day_of_week' (0-6, понедельник=0) без столбца 'pickup_datetime'.
    """
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])
    df["hour"] = df["pickup_datetime"].dt.hour
    df["day_of_week"] = df["pickup_datetime"].dt.dayofweek
    return df.drop("pickup_datetime", axis=1)
