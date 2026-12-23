"""Ophalen en bewaren van openbare data: EPEX-prijzen NL en weersverwachtingen."""
import json
import time
from pathlib import Path

import pandas as pd
import requests

CACHE = Path(__file__).parent / "cache"
TZ = "Europe/Amsterdam"
START = "2024-02-01"  # Open-Meteo bewaart oude verwachtingen vanaf januari 2024

# Wind en zon in NL en Duitsland bepalen samen een groot deel van de NL-prijs.
PLAATSEN = {
    "nlzee": (52.6, 4.0),
    "nlland": (52.1, 5.4),
    "denoord": (53.8, 9.5),
    "demidden": (50.5, 9.5),
}
VARS = {"wind": "wind_speed_100m", "zon": "shortwave_radiation", "temp": "temperature_2m"}
LEADS = range(1, 8)


def _get(url, params, pogingen=6):
    for n in range(pogingen):
        try:
            r = requests.get(url, params=params, timeout=90,
                             headers={"User-Agent": "epex-nl-voorspelling"})
        except requests.RequestException:
            if n == pogingen - 1:
                raise
            time.sleep(10 * (n + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            wacht = r.headers.get("Retry-After", "")
            time.sleep(min(int(wacht), 300) if wacht.isdigit() else 35 * (n + 1))
            continue
        if not r.ok:
            raise RuntimeError(f"{url} gaf {r.status_code}: {r.text[:300]}")
        return r.json()
    raise RuntimeError(f"{url} bleef onbereikbaar na {pogingen} pogingen")


# ---------- prijzen ----------

def lees_prijs_json(j):
    """Verwerkt zowel het v2- als het v1-formaat van Energy-Charts naar een reeks in UTC."""
    if "data" in j:
        t = pd.to_datetime([r["timestamp"] for r in j["data"]], utc=True)
        p = [r["values"].get("day_ahead_price") for r in j["data"]]
    else:
        t = pd.to_datetime(j["unix_seconds"], unit="s", utc=True)
        p = j["price"]
    return pd.Series(pd.to_numeric(pd.Series(p), errors="coerce").values, index=t,
                     name="prijs", dtype=float).dropna()


def _prijs_blok(start, eind):
    basis = "https://api.energy-charts.info"
    params = {"bzn": "NL", "start": str(start), "end": str(eind)}
    try:
        return lees_prijs_json(_get(f"{basis}/v2/price", params))
    except (RuntimeError, KeyError, ValueError):
        time.sleep(31)
        return lees_prijs_json(_get(f"{basis}/price", params))


def _laad(naam):
    f = CACHE / naam
    if not f.exists():
        return None
    df = pd.read_csv(f, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def _bewaar(df, naam):
    CACHE.mkdir(exist_ok=True)
    df.to_csv(CACHE / naam, float_format="%.2f")


def _blokken(van, tot, dagen=180):
    while van <= tot:
        eind = min(van + pd.Timedelta(days=dagen - 1), tot)
        yield van.date(), eind.date()
        van = eind + pd.Timedelta(days=1)


def _samen(oud, nieuw):
    df = pd.concat([d for d in (oud, *nieuw) if d is not None])
    return df[~df.index.duplicated(keep="last")].sort_index()


def prijzen():
    """Day-aheadprijzen NL per uur (gemiddelde van de kwartieren), index in UTC."""
    oud = _laad("prijzen.csv.gz")
    vandaag = pd.Timestamp.now(TZ).tz_localize(None).normalize()
    van = pd.Timestamp(START)
    if oud is not None and len(oud):
        van = oud.index[-1].tz_convert(TZ).tz_localize(None).normalize() - pd.Timedelta(days=3)
        # Dagen die eerder onvolledig waren opnieuw proberen, tot 30 dagen terug.
        dag = oud.index.tz_convert(TZ).tz_localize(None).normalize()
        venster = pd.date_range(max(dag.min(), vandaag - pd.Timedelta(days=30)), dag.max(), freq="D")
        gaten = venster[pd.Series(1, dag).groupby(level=0).sum().reindex(venster, fill_value=0) < 23]
        if len(gaten):
            van = min(van, gaten[0])
    nieuw = []
    for i, (a, b) in enumerate(_blokken(van, vandaag + pd.Timedelta(days=1))):
        if i:
            time.sleep(31)  # limiet van Energy-Charts: 2 verzoeken per minuut
        s = _prijs_blok(a, b)
        nieuw.append(s.resample("1h").mean().dropna().to_frame("prijs"))
    df = _samen(oud, nieuw)
    _bewaar(df, "prijzen.csv.gz")
    return df["prijs"]


# ---------- weer ----------

def _weer(url, plaats, suffixen, extra):
    """Eén locatie; valt terug op wind op 120 m als 100 m er niet is."""
    lat, lon = PLAATSEN[plaats]
    laatste_fout = None
    for wind in ("wind_speed_100m", "wind_speed_120m"):
        namen = {f"{(wind if v == 'wind' else api)}{s}": f"{plaats}_{v}{k}"
                 for v, api in VARS.items() for s, k in suffixen}
        try:
            h = _get(url, {"latitude": lat, "longitude": lon, "hourly": ",".join(namen),
                           "wind_speed_unit": "ms", "timeformat": "unixtime",
                           "timezone": "GMT", **extra})["hourly"]
        except RuntimeError as e:
            laatste_fout = e
            continue
        df = pd.DataFrame({n: pd.to_numeric(pd.Series(h[a]), errors="coerce")
                           for a, n in namen.items()})
        df.index = pd.to_datetime(h["time"], unit="s", utc=True)
        if df.filter(like="_wind").notna().any().any():
            # Straling is het gemiddelde van het VOORGAANDE uur, prijzen gelden voor het komende uur.
            zon = [c for c in df if "_zon" in c]
            df[zon] = df[zon].shift(-1)
            return df
    raise laatste_fout or RuntimeError(f"Geen winddata voor {plaats}")


def weer_archief():
    """Wat 1 t/m 7 dagen vooraf VOORSPELD werd. Dat maakt een eerlijke backtest mogelijk."""
    oud = _laad("weer.csv.gz")
    gisteren = pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
    van = pd.Timestamp(START)
    if oud is not None and len(oud):
        van = min(oud.index[-1].tz_localize(None).normalize(), gisteren) - pd.Timedelta(days=2)
    suffixen = [(f"_previous_day{k}", k) for k in LEADS]
    nieuw = []
    for a, b in _blokken(van, gisteren):
        delen = []
        for plaats in PLAATSEN:
            delen.append(_weer("https://previous-runs-api.open-meteo.com/v1/forecast", plaats,
                               suffixen, {"start_date": str(a), "end_date": str(b)}))
            time.sleep(5 if (b - a).days > 30 else 0.5)
        blok = pd.concat(delen, axis=1)
        nieuw.append(blok.iloc[:-1])  # laatste uur mist straling door de verschuiving
    df = _samen(oud, nieuw)
    _bewaar(df, "weer.csv.gz")
    return df


def weer_nu():
    """Actuele verwachting voor de komende 10 dagen (plus de afgelopen 2)."""
    return pd.concat([_weer("https://api.open-meteo.com/v1/forecast", p, [("", "")],
                            {"forecast_days": 10, "past_days": 2}) for p in PLAATSEN], axis=1)
