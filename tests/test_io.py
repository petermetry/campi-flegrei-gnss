import datetime as dt
from pathlib import Path

from cfgnss import io

DATA = Path(__file__).parent / "data"


def test_parse_dates():
    assert io.parse_yymmmdd("22DEC16") == dt.date(2022, 12, 16)
    assert io.parse_yymmmdd("98JAN01") == dt.date(1998, 1, 1)


def test_read_tenv3():
    df = io.read_tenv3(DATA / "SAMPLE.EU.tenv3")
    assert list(df.columns[:5]) == ["t", "date", "e", "n", "u"]
    assert df.attrs["station"] == "LICO"
    assert 14.0 < df.attrs["lon"] < 14.1 and 40.8 < df.attrs["lat"] < 40.9
    assert df["date"].iloc[0] == dt.datetime(2004, 1, 1)


def test_read_steps():
    steps = io.read_steps(DATA / "steps_sample.txt", "LICO")
    kinds = [s.kind for s in steps]
    assert kinds.count(1) == 3 and kinds.count(2) == 3
    deep = [s for s in steps if s.info == "us7000s39n"][0]
    assert deep.magnitude == 6.0 and deep.distance_km == 34.517
