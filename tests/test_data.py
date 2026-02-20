from src.data import load_data


def test_load_data():
    """Tests that load_data function returns a non-empty DataFrame.

    Loads the uber.csv dataset using the load_data function and verifies
    that the resulting DataFrame is not empty.
    """
    df = load_data("data/uber.csv")
    assert not df.empty
