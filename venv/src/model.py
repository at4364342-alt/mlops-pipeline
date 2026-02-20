from sklearn.ensemble import GradientBoostingRegressor


class TaxiFareModel:
    """Модель предсказания стоимости поездки такси на основе Gradient Boosting.

    Обертка над GradientBoostingRegressor из scikit-learn для прогнозирования
    тарифов такси по признакам поездки.
    """

    def __init__(self):
        """Инициализирует модель GradientBoostingRegressor с параметрами по умолчанию."""
        self.model = GradientBoostingRegressor()

    def fit(self, X, y):
        """Обучает модель на тренировочных данных.

        Args:
            X (pd.DataFrame or np.ndarray): Матрица признаков поездок.
                Ожидаются числовые признаки (pickup_datetime, pickup_longitude, etc.).
            y (pd.Series or np.ndarray): Целевая переменная - стоимость поездки (fare_amount).

        Returns:
            None
        """
        self.model.fit(X, y)

    def predict(self, X):
        """Предсказывает стоимость поездки для новых данных.

        Args:
            X (pd.DataFrame or np.ndarray): Матрица признаков для предсказания.
                Должна иметь те же признаки, что использовались при обучении.

        Returns:
            np.ndarray: Предсказанные стоимости поездок (fare_amount).
        """
        return self.model.predict(X)
