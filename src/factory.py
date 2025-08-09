import pandas as pd
from typing import Any, Dict, List, Union

from src.bindings import Stream


class StreamFactory:

    @staticmethod
    def from_dataframe(df: pd.DataFrame) -> Stream:
        return Stream(df)

    @staticmethod
    def from_dict(data: Union[Dict[str, List[Any]], List[Dict[str, Any]]]) -> Stream:
        return Stream(pd.DataFrame(data))

    @staticmethod
    def from_json(data: str) -> Stream:
        return Stream(pd.read_json(data))