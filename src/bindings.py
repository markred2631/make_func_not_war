from typing import Callable, Any, Dict, Optional, Union, Iterable, Mapping
import pandas as pd

Predicate = Callable[[pd.Series], bool]
MapFunc = Callable[[pd.Series], Union[pd.Series, Dict[str, Any], Any]]
ReduceFn = Callable[[Any, pd.Series], Any]


class Stream:

    def __init__(self, df: pd.DataFrame, copy: bool = True):
        self._df = df.copy() if copy else df

    # ---------- basics ----------
    def index(self, col: Union[str, list], drop: bool = True) -> "Stream":
        self._df = self._df.set_index(col, drop=drop)
        return self

    def filter_by_index(self, value: Union[Any, Iterable[Any]]) -> "Stream":
        """Filter by *index* value(s)."""
        vals = list(value) if isinstance(value, (list, tuple, set)) else [value]
        self._df = self._df.loc[self._df.index.isin(vals)]
        return self

    def drop_duplicates_by_index(self, keep: str = "first") -> "Stream":
        """
        Drop duplicate rows based on the *current index*.

        Parameters
        ----------
        keep : {"first", "last", False}, default "first"
            Which duplicate to keep. Same semantics as ``pandas.Index.duplicated``:
            - "first": keep the first occurrence and drop later ones
            - "last": keep the last occurrence and drop earlier ones
            - False: drop all duplicates

        Returns
        -------
        Stream
            The same stream instance (chainable).

        Notes
        -----
        Works with ``MultiIndex`` (dedup is performed on the full index key).

        Examples
        --------
        >>> s = (stream(df)
        ...      .index("city")
        ...      .drop_duplicates_by_index()  # keep first city only
        ...      .to_dataframe())
        """
        self._df = self._df[~self._df.index.duplicated(keep=keep)]
        return self

    def drop_duplicates_by(self, cols: Union[str, Iterable[str]], keep: str = "first") -> "Stream":
        """
        Drop duplicate rows considering only the given column(s).

        Parameters
        ----------
        cols : str or Iterable[str]
            Column name or list of column names that define duplicates.
        keep : {"first", "last", False}, default "first"
            Which duplicate to keep. Same semantics as ``pandas.DataFrame.drop_duplicates``.

        Returns
        -------
        Stream
            The same stream instance (chainable).

        Raises
        ------
        KeyError
            If any column in ``cols`` does not exist.

        Examples
        --------
        Keep the first combination of (name, surname), then keep the *last* by email:

        >>> s = (stream(df)
        ...      .drop_duplicates_by(["name", "surname"])      # keep first combo
        ...      .drop_duplicates_by("email", keep="last"))    # keep last by email

        Get the final dataframe:

        >>> out = s.to_dataframe()
        """
        subset = [cols] if isinstance(cols, str) else list(cols)
        missing = set(subset) - set(self._df.columns)
        if missing:
            raise KeyError(f"Missing columns: {sorted(missing)}")
        self._df = self._df.drop_duplicates(subset=subset, keep=keep)
        return self

    def rename(self, columns: Optional[Union[Mapping[str, str], Callable[[str], str]]] = None) -> 'Stream':
        self._df = self._df.rename(columns=columns)
        return self

    # ---------- functional ops ----------
    def filter(self, predicate: Optional[Predicate] = None,
               mask: Optional[pd.Series] = None,
               query: Optional[str] = None) -> "Stream":
        """Keep rows where mask/predicate/query is True."""
        if query is not None:
            self._df = self._df.query(query)
            return self
        if mask is None:
            if predicate is None:
                raise ValueError("Provide predicate, mask or query.")
            mask = self._df.apply(predicate, axis=1)
        self._df = self._df.loc[mask]
        return self

    def map(self, fn: MapFunc, into: Optional[str] = None) -> "Stream":
        """
        Apply fn(row). If fn returns:
          - scalar: set/append to column `into` (required), else 'result'
          - dict or Series: joined as multiple columns
        """
        out = self._df.apply(fn, axis=1)
        if isinstance(out.iloc[0] if len(out) else None, (pd.Series, dict)):
            # expand/join multiple columns
            expanded = pd.DataFrame(list(out), index=self._df.index)
            self._df = self._df.join(expanded)
        else:
            col = into or "result"
            self._df[col] = out
        return self

    def slice(self, start: Optional[int] = None,
              stop: Optional[int] = None,
              step: Optional[int] = None) -> "Stream":
        self._df = self._df.iloc[slice(start, stop, step)]
        return self

    # ---------- terminals ----------
    def sum(self, col: Optional[str] = None):
        """Terminal: returns a value/Series, does not return Stream."""
        return self._df[col].sum() if col else self._df.sum(numeric_only=True)

    def reduce(self, fn: ReduceFn, initial: Any):
        """Terminal: fold rows left-to-right with (acc, row) -> acc."""
        acc = initial
        for _, row in self._df.iterrows():
            acc = fn(acc, row)
        return acc

    # ---------- HTTP helpers (per-row) ----------
    def http_get(self, url, *, params=None, headers=None,
                 into: str = "response", status_into: str = "status",
                 parse_json: bool = True, timeout: float = 10,
                 concurrency: int = 1) -> "Stream":
        raise NotImplementedError('TODO')

    def http_post(self, url, *, json_body=None, data=None, headers=None,
                  into: str = "response", status_into: str = "status",
                  parse_json: bool = True, timeout: float = 10,
                  concurrency: int = 1) -> "Stream":
        raise NotImplementedError('TODO')

    # ---------- utils ----------
    def to_dataframe(self) -> pd.DataFrame:
        return self._df.copy()


def stream(df: pd.DataFrame) -> Stream:
    return Stream(df)
