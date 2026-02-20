import pandas as pd


def load_data(path):
    """Загружает данные из CSV файла

    Args:
        path: Путь к CSV файлу с данными.

    Returns:
        pandas.DataFrame: Загруженный датасет.

    Raises:
        FileNotFoundError: Если файл по указанному пути не найден.
        pd.errors.EmptyDataError: Если файл пустой.
        pd.errors.ParserError: Если файл имеет некорректный CSV формат.
    """
    return pd.read_csv(path)


def split_data(data):
    """Разделяет данные на обучающую и тестовую выборки.

    Args:
        data: pandas.DataFrame с признаками и целевой переменной 'fare_amount'.

    Returns:
        Кортеж из четырех элементов:
            X_train: Обучающие признаки (pd.DataFrame).
            X_test: Тестовые признаки (pd.DataFrame).
            y_train: Обучающая целевая переменная (pd.Series).
            y_test: Тестовая целевая переменная (pd.Series).

    Raises:
        KeyError: Если в данных отсутствует колонка 'fare_amount'.
        ValueError: Если данные пустые или имеют некорректный формат.
    """
    from sklearn.model_selection import train_test_split

    features = data.drop("fare_amount", axis=1)
    target = data["fare_amount"]
    return train_test_split(features, target, test_size=0.2)
