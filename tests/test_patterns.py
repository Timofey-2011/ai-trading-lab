import pytest
from fastapi.testclient import TestClient

from lab.main import create_app
from lab.pattern_geometry import Pivot, channel, diamond, interpolate, reversal
from lab.patterns import GEOMETRY_LABELS, analyze_patterns


@pytest.mark.parametrize(("prices", "top", "bottom"), [
    ((120, 100, 121), "double_top", "double_bottom"),
    ((120, 100, 121, 102, 120), "triple_top", "triple_bottom"),
    ((120, 100, 130, 102, 120), "head_shoulders", "inverse_head_shoulders"),
])
def test_reversal_shapes(prices, top, bottom):
    for sign, expected in ((1, top), (-1, bottom)):
        points = tuple(Pivot(i * 4, price if sign == 1 else 240 - price, sign * (-1)**i)
                       for i, price in enumerate(prices))
        shape = reversal(points, 3)
        assert shape.kind == expected
        line = shape.lower if sign == 1 else shape.upper
        index = points[-1].index + 2
        assert shape.breakout(index, interpolate(line, index) - 2 * sign,
                              interpolate(line, index - 1) + 2 * sign, .1) == -sign


@pytest.mark.parametrize(("top", "bottom", "pole", "expected"), [
    (0, .35, None, "ascending_triangle"),
    (-.35, 0, None, "descending_triangle"),
    (-.18, .18, None, "symmetrical_triangle"),
    (.25, -.25, None, "expanding_triangle"),
    (.20, .60, None, "rising_wedge"),
    (-.60, -.20, None, "falling_wedge"),
    (-.20, -.20, Pivot(-4, 60, -1), "flag"),
    (-.18, .18, Pivot(-4, 60, -1), "pennant"),
])
def test_channel_shapes(top, bottom, pole, expected):
    points = tuple(Pivot(i, 120 + i * top if i % 8 == 0 else 100 + i * bottom, 1 if i % 8 == 0 else -1)
                   for i in range(0, 24, 4))
    assert channel(points, pole, 3).kind == expected


def test_diamond_and_geometry_catalog():
    points = tuple(
        Pivot(i, 120 + i * .4 if i <= 16 else 126.4 - (i - 16) * .65, 1) if i % 8 == 0
        else Pivot(i, 100 - i * .4 if i <= 20 else 92 + (i - 20) * .65, -1)
        for i in range(0, 40, 4)
    )
    assert diamond(points, 3).kind == "diamond"
    assert len(GEOMETRY_LABELS) == 15


def candles(prices):
    return [{"time": i * 60, "close_time": (i + 1) * 60, "open": price - .03,
             "high": price + .4, "low": price - .4, "close": price, "volume": 10, "closed": True}
            for i, price in enumerate(prices)]


def test_confirmation_is_causal_and_does_not_span_a_gap():
    # Constructed geometry used only as a deterministic test fixture.
    prices = [104, 106, 108, 110, 112, 115, 120, 118, 115, 112, 109, 106, 103,
              105, 108, 112, 116, 118, 120, 117, 113, 109, 106, 104, 101, 100]
    data = candles(prices)
    result = analyze_patterns(data, 60)["items"]
    top = next(hit for hit in result if hit["kind"] == "double_top")
    assert top["confirmed_at"] == data[24]["close_time"]
    assert top["lines"] and top["bar_time"] == data[24]["time"]
    for stop in range(1, len(data)):
        assert analyze_patterns(data[:stop], 60)["items"] == [
            hit for hit in result if hit["confirmed_at"] <= data[stop - 1]["close_time"]
        ]
    assert not any(hit["kind"] == "double_top" for hit in analyze_patterns(data[:13] + data[14:], 60)["items"])


def test_ta_lib_doji_filters_forming_candle():
    data = candles([100] * 16)
    result = analyze_patterns(data, 60)["items"]
    assert any(hit["kind"] == "doji" and hit["bar_time"] == data[-1]["time"] for hit in result)
    data[-1]["closed"] = False
    result = analyze_patterns(data, 60)["items"]
    assert result and all(hit["bar_time"] < data[-1]["time"] for hit in result)


def test_demo_pattern_api_is_opt_in_and_labelled(tmp_path):
    route = "/api/demo/candles/DEMO-B"
    with TestClient(create_app(tmp_path / "patterns.sqlite3"), base_url="http://localhost") as client:
        assert "patterns" not in client.get(route).json()
        payload = client.get(route + "?patterns=true").json()
    assert payload["source"] == "synthetic"
    assert payload["patterns"]["items"]
