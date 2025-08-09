from pathlib import Path
from typing import Generator

import pandas as pd
import pytest

from src.bindings import stream
from src.factory import StreamFactory


### FIXTURES ###


@pytest.fixture
def df_people() -> Generator[pd.DataFrame, None, None]:
    yield pd.DataFrame([
        {"name": "Luca", "surname": "Rossi", "city": "Milan"},
        {"name": "Giulia", "surname": "Bianchi", "city": "Rome"},
        {"name": "Marco", "surname": "Verdi", "city": "Naples"},
        {"name": "Sara", "surname": "Gallo", "city": "Milan"},
        {"name": "Francesco", "surname": "Ricci", "city": "Florence"},
        {"name": "Chiara", "surname": "Marini", "city": "Bologna"},
        {"name": "Alessandro", "surname": "Conti", "city": "Venice"},
        {"name": "Luca", "surname": "Rossi", "city": "Milan"},
        {"name": "Davide", "surname": "Greco", "city": "Bari"},
        {"name": "Marta", "surname": "Romano", "city": "Palermo"}
    ])


@pytest.fixture
def df_other_people() -> Generator[pd.DataFrame, None, None]:
    yield pd.DataFrame(
        [
            {"name": "Luca", "surname": "Rossi", "age": 30, "email": "luca@example.com"},
            {"name": "Giulia", "surname": "Bianchi", "age": 17, "email": "giulia@example.com"},
        ]
    )


FIXTURES_DIR = Path(__file__).parent / "fixtures"


### TESTS ###


def test_index(df_people: pd.DataFrame):
    df = stream(df_people).index(col='city').to_dataframe()

    assert list(df.index) == ['Milan', 'Rome', 'Naples', 'Milan', 'Florence', 'Bologna', 'Venice', 'Milan', 'Bari', 'Palermo']


def test_filter_by_one_city(df_people: pd.DataFrame):
    df = (stream(df_people)
          .index(col='city')
          .filter_by_index('Milan')
          .to_dataframe())

    assert list(df.index) == ['Milan', 'Milan', 'Milan']


def test_filter_by_multiple_cities(df_people: pd.DataFrame):
    df = (stream(df_people)
          .index(col='city')
          .filter_by_index(['Milan', 'Venice'])
          .to_dataframe())

    assert list(df.index) == ['Milan', 'Milan', 'Venice', 'Milan']


def test_drop_duplicates(df_people: pd.DataFrame):
    df = (stream(df_people)
          .index(col='city')
          .drop_duplicates_by(['name', 'surname'])
          .to_dataframe())

    assert len(df_people) - len(df) == 1
    assert df.iloc[0].to_list() == ['Luca', 'Rossi']


def test_rename_columns(df_people: pd.DataFrame):
    df = (stream(df_people)
          .index(col='city')
          .rename({'name': 'username'})
          .to_dataframe())

    assert list(df.columns) == ['username', 'surname']


def test_filter_by_predicate(df_people: pd.DataFrame):
    df = (stream(df_people)
          .index(col='city')
          .filter(lambda pd_series: pd_series['name'] == 'Luca')
          .to_dataframe())

    assert len(df) == 2
    assert list(df['name']) == ['Luca', 'Luca']


def test_map_scalar_default_column(df_other_people: pd.DataFrame):
    # Given
    s = stream(df_other_people)

    # When
    df = s.map(lambda r: len(r["name"])).to_dataframe()

    # Then
    assert "result" in df
    assert df["result"].tolist() == [4, 6]


def test_map_scalar_custom_column(df_other_people: pd.DataFrame):
    # Given
    s = stream(df_other_people)

    # When
    df = s.map(lambda r: r["age"] >= 18, into="is_adult").to_dataframe()

    # Then
    assert "is_adult" in df
    assert df["is_adult"].tolist() == [True, False]


def test_map_returns_dict_joins_multiple_columns(df_other_people: pd.DataFrame):
    # Given
    s = stream(df_other_people)

    # When
    df = s.map(lambda r: {"full": f"{r['name']} {r['surname']}", "name_len": len(r["name"])}).to_dataframe()

    # Then
    assert "full" in df and "name_len" in df
    assert df.loc[0, "full"] == "Luca Rossi"
    assert df.loc[1, "full"] == "Giulia Bianchi"
    assert df["name_len"].tolist() == [4, 6]


def test_map_preserves_index_on_join(df_other_people: pd.DataFrame):
    # Given
    df_indexed = df_other_people.set_index("email")
    s = stream(df_indexed)

    # When
    df = s.map(lambda r: {"initials": f"{r['name'][0]}{r['surname'][0]}"}).to_dataframe()

    # Then
    assert (df.index == df_indexed.index).all()
    assert df.loc["luca@example.com", "initials"] == "LR"


def test_map_empty_dataframe_scalar_branch_creates_empty_column():
    # Given
    s = stream(pd.DataFrame(columns=["name"]))

    # When
    df = s.map(lambda r: 123).to_dataframe()  # into=None -> 'result'

    # Then
    assert "result" in df
    assert len(df) == 0


def test_map_dict_with_missing_keys_results_in_nan(df_other_people: pd.DataFrame):
    # Given
    s = stream(df_other_people)

    # When
    def sometimes_missing(r: pd.Series):
        return {"x": 1, "y": 2} if r["age"] >= 18 else {"x": 9}
    df = s.map(sometimes_missing).to_dataframe()

    # Then
    assert "x" in df and "y" in df
    assert df["x"].tolist() == [1, 9]
    assert pd.isna(df.loc[1, "y"])


def test_from_json_reads_dataframe():
    json_path = FIXTURES_DIR / "sample.json"
    json_data = json_path.read_text(encoding="utf-8")

    stream = StreamFactory.from_json(json_data)
    df = stream.to_dataframe()

    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["name", "city"]
    assert df.iloc[0].to_dict() == {"name": "Luca", "city": "Milan"}