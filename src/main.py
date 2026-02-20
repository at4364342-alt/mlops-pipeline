from src.data import load_data, split_data
from src.features import add_time_features
from src.model import TaxiFareModel

"""Загружает данные такси, создает признаки и обучает модель предсказания стоимости поездки.

Этап 1 из ML пайплайна lesson-08. 
Выполняет полную обработку данных и обучение модели TaxiFareModel.
Выводит R² метрику на тестовой выборке.

Typical usage example:
  python train.py
"""

# Глобальная переменная
DATA_PATH = "data/main.csv"


def main():
    """Основная функция пайплайна: от данных до обученной модели."""
    # Загрузка и обработка данных
    raw_data = load_data(DATA_PATH)
    processed_data = add_time_features(raw_data)
    X_train, X_test, y_train, y_test = split_data(processed_data)

    # Обучение модели
    model = TaxiFareModel()
    model.fit(X_train, y_train)

    # Оценка_
    score = model.model.score(X_test, y_test)
    print(f"R²: {score:.2f}")


if __name__ == "__main__":
    main()
