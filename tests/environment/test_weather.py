"""WeatherFetcher (OpenWeatherMap adapter).

No network: ``tests/environment/conftest.py`` blocks ``urlopen`` and sockets; fakes replace
``urllib.request.urlopen`` and ``time.time``. Sentinel key only, never a real one.
"""
from __future__ import annotations

import json
import logging
import math
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request

import pytest

from tests import targets as t

SENTINEL = "SENTINEL-NOT-A-KEY"
DEFAULTS = {"wind_speed_ref": 5.0, "wind_dir_deg": 270.0, "humidity_sl": 60.0,
            "turbulence_Cn2": 1e-14, "temperature_c": 15.0, "temp_lapse_rate_K_per_m": 0.0065,
            "inversion_height_m": 300.0, "source": "default", "fetched_at": 0.0}
DAY = {"wind": {"speed": 2.5, "deg": 90}, "main": {"humidity": 70, "temp": 10},
       "clouds": {"all": 20}, "dt": 1729425600}            # 2024-10-20 12:00 UTC → class B
NIGHT = {"wind": {"speed": 2.5, "deg": 90}, "main": {"humidity": 70, "temp": 10},
         "clouds": {"all": 20}}                             # no "dt" → hour 0 → class F
FIELDS = ("ground_elev", "h_r0", "wind_speed_ref", "wind_dir_rad", "wind_ref_h", "wind_power",
          "Cn2", "temp_lapse_rate_K_per_m", "inversion_height_m")


class _Resp:
    def __init__(self, body: bytes):
        self._b = body

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeUrlopen:
    """Records (url, timeout); returns a payload or raises."""

    def __init__(self, payload=None, raises=None, body=None):
        self.calls, self.payload, self.raises, self.body = [], payload, raises, body

    def __call__(self, url, timeout=None):
        self.calls.append((url, timeout))
        if self.raises is not None:
            raise self.raises
        return _Resp(self.body if self.body is not None else json.dumps(self.payload).encode())


def _clock(monkeypatch, value):
    box = {"now": value}
    monkeypatch.setattr(time, "time", lambda: box["now"])
    return box


def _atmo():
    return t.make_atmo(ground_elevation=300.0, humidity_sea_level=80.0, wind_speed_ref=8.0,
                       wind_dir_deg=90.0, wind_power_exp=0.2, turbulence_Cn2=1e-13,
                       temp_lapse_rate_K_per_m=-0.004, inversion_height_m=500.0)


def _state(a):
    return {f: (getattr(a, f), type(getattr(a, f))) for f in FIELDS}


# ── 3.4a ─────────────────────────────────────────────────────────

def test_network_guard_active(_no_network):
    assert urllib.request.urlopen is _no_network
    assert socket.socket.connect is _no_network
    assert socket.create_connection is _no_network
    assert socket.getaddrinfo is _no_network
    assert "OWM_API_KEY" not in os.environ
    with pytest.raises(RuntimeError):             # not URLError/OSError: fail-soft must not swallow it
        _no_network()


@pytest.mark.parametrize("key", ["", None], ids=["empty", "none"])
def test_no_key_returns_defaults(key):
    f = t.WeatherFetcher(api_key=key, verbose=False)
    assert f.api_key == ""
    got = f.get()
    assert got == DEFAULTS
    got["wind_speed_ref"] = 99.0
    assert f.get() == DEFAULTS


def test_no_key_apply_keeps_the_configured_profile():
    a = _atmo()
    before = _state(a)
    t.WeatherFetcher(api_key="", verbose=False).apply_to_profile(a)
    assert _state(a) == before
    assert (a.h_r0, a.wind_speed_ref, a.Cn2) == (80.0, 8.0, 1e-13)
    assert a.wind_dir_rad == math.radians(90.0)
    assert (a.temp_lapse_rate_K_per_m, a.inversion_height_m) == (-0.004, 500.0)


def test_live_fetch_parses_payload(monkeypatch):
    fake = FakeUrlopen(DAY)
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    _clock(monkeypatch, 1000.0)
    f = t.WeatherFetcher(api_key=SENTINEL, verbose=False)
    got = f.get()
    assert got == {"wind_speed_ref": 2.5, "wind_dir_deg": 90.0, "humidity_sl": 70.0,
                   "turbulence_Cn2": 3e-13, "temperature_c": 10.0,
                   "temp_lapse_rate_K_per_m": 0.007, "inversion_height_m": 300.0,
                   "source": "live", "fetched_at": 1000.0}
    assert len(fake.calls) == 1
    url, timeout = fake.calls[0]
    u = urllib.parse.urlsplit(url)
    q = dict(urllib.parse.parse_qsl(u.query))
    assert (u.scheme, u.netloc, u.path) == ("https", "api.openweathermap.org", "/data/2.5/weather")
    assert q == {"lat": "50.5", "lon": "19.5", "units": "metric", "appid": SENTINEL}
    assert timeout == 5
    a = _atmo()
    f.apply_to_profile(a)
    assert a.wind_dir_rad == math.radians(90.0) and type(a.wind_dir_rad) is float
    assert a.Cn2 == 3e-13 and len(fake.calls) == 1


def test_wall_clock_gate(monkeypatch):
    fake = FakeUrlopen(NIGHT)
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    clk = _clock(monkeypatch, 1000.0)
    f = t.WeatherFetcher(api_key=SENTINEL, refresh_interval=60.0, verbose=False)
    f.get()
    clk["now"] = 1059.9
    f.get()
    assert len(fake.calls) == 1
    clk["now"] = 1060.0
    assert f.get()["fetched_at"] == 1060.0
    assert len(fake.calls) == 2


@pytest.mark.parametrize("kind", ["url_error", "bad_json", "bad_value"])
def test_fail_soft(monkeypatch, caplog, capsys, kind):
    fake = {"url_error": FakeUrlopen(raises=urllib.error.URLError("down")),
            "bad_json": FakeUrlopen(body=b"not json"),
            "bad_value": FakeUrlopen({"wind": {"speed": "fast"}})}[kind]
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    _clock(monkeypatch, 1000.0)
    f = t.WeatherFetcher(api_key=SENTINEL, verbose=True)
    with caplog.at_level(logging.WARNING, logger=t.WeatherFetcher.__module__):
        assert f.get() == DEFAULTS
        assert f.get() == DEFAULTS
    assert len(fake.calls) == 2                       # fetched_at unchanged → retried on every call
    recs = [r for r in caplog.records if r.name == t.WeatherFetcher.__module__]
    assert len(recs) == 2 and all(r.levelno == logging.WARNING for r in recs)
    head = "WeatherFetcher: parse error" if kind == "bad_value" else "WeatherFetcher: fetch failed"
    assert all(r.getMessage().startswith(head) for r in recs)
    out = capsys.readouterr()
    assert SENTINEL not in caplog.text + out.out + out.err


def test_key_is_redacted_in_errors(monkeypatch, caplog):
    """The key never appears in a log line or an exception (raw or URL-quoted)."""
    import http.client

    key = SENTINEL + " x/y"

    def invalid_url(url, *a, **k):
        raise http.client.InvalidURL(f"URL can't contain control characters. {url!r}")

    def url_error(url, *a, **k):
        raise urllib.error.URLError(f"down: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", invalid_url)
    _clock(monkeypatch, 1000.0)
    with pytest.raises(RuntimeError) as ei:
        t.WeatherFetcher(api_key=key, verbose=False).get()
    text = str(ei.value) + repr(ei.value.__cause__) + repr(ei.value.__context__)
    assert "<redacted>" in str(ei.value) and SENTINEL not in text
    assert ei.value.__cause__ is None and ei.value.__context__ is None
    monkeypatch.setattr(urllib.request, "urlopen", url_error)
    with caplog.at_level(logging.WARNING, logger=t.WeatherFetcher.__module__):
        t.WeatherFetcher(api_key=key, verbose=False).get()
    assert "<redacted>" in caplog.text and SENTINEL not in caplog.text


def test_verbose_print_has_no_key(monkeypatch, capsys):
    monkeypatch.setattr(urllib.request, "urlopen", FakeUrlopen(NIGHT))
    _clock(monkeypatch, 1000.0)
    got = t.WeatherFetcher(api_key=SENTINEL, verbose=True).get()
    assert (got["turbulence_Cn2"], got["temp_lapse_rate_K_per_m"], got["inversion_height_m"]) == (
        3e-15, -0.004, 250.0)
    out = capsys.readouterr()
    assert out.out == ("[Weather] live  wind=2.5 m/s @ 90°  RH=70%  T=10.0°C  "
                       "Cn2=3.0e-15  inv=250m\n")
    assert SENTINEL not in out.out + out.err


PASQUILL = [  # (wind m/s, cloud fraction, UTC hour, class)
    (1.0, 0.2, 12, "A"), (2.5, 0.2, 12, "B"), (4.0, 0.2, 12, "C"), (6.0, 0.2, 12, "D"),
    (1.0, 0.2, 9, "A"), (1.0, 0.2, 15, "A"), (1.0, 0.2, 6, "B"), (2.5, 0.2, 18, "B"),
    (4.0, 0.2, 7, "C"), (6.0, 0.2, 7, "D"), (1.0, 0.6, 12, "C"), (3.0, 0.6, 12, "D"),
    (1.0, 0.8, 12, "D"), (1.0, 0.2, 22, "F"), (3.0, 0.2, 22, "E"), (1.0, 0.6, 22, "D"),
    (1.0, 0.2, 5, "F"), (2.0, 0.2, 19, "F"), (6.0, 0.6, 12, "D"),
]


def test_pasquill_table():
    got = [t.pasquill_class(u, c, h) for u, c, h, _ in PASQUILL]
    assert got == [cls for *_, cls in PASQUILL]


# ── 3.4b ─────────────────────────────────────────────────────────


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_parse_hour_timezone_aware(monkeypatch):
    _clock(monkeypatch, 1000.0)
    base = {"wind": {"speed": 1.0, "deg": 0}, "main": {"humidity": 50, "temp": 5},
            "clouds": {"all": 20}}
    old_tz = os.environ.get("TZ")
    old_offset = (time.timezone, time.altzone, time.daylight)
    os.environ["TZ"] = "Asia/Kolkata"                 # UTC+5:30: a local-time hour would differ
    if hasattr(time, "tzset"):
        time.tzset()
    try:
        if hasattr(time, "tzset"):
            assert time.localtime(0).tm_min == 30    # zone present (+5:30), else tzset fell back to UTC
        for dt, cn2 in ((1729425600, 1e-12), (1729407600, 3e-13), (1729461600, 3e-15),
                        (-3600, 3e-15)):
            got = t.WeatherFetcher._parse({**base, "dt": dt})
            assert got["turbulence_Cn2"] == cn2 and got["fetched_at"] == 1000.0
    finally:
        if old_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old_tz
        if hasattr(time, "tzset"):
            time.tzset()
    # the finally above restores even when an assert fails; this checks that it did
    assert os.environ.get("TZ") == old_tz
    assert (time.timezone, time.altzone, time.daylight) == old_offset
