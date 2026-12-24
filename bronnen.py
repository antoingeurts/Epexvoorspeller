"""Ophalen en bewaren van openbare data: EPEX-prijzen NL en weersverwachtingen."""
import json
import time
import xml.etree.ElementTree as ET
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
# Buurlanden: bij windstilte in heel Europa valt goedkope import weg.
PLAATSEN_EU = {
    "noordzee": (54.3, 6.5), "engeland": (53.5, 0.5), "frankrijk": (49.3, 2.8),
    "denemarken": (56.0, 8.8), "polen": (52.8, 17.0), "dezuid": (48.6, 10.8),
    "tsjechie": (49.5, 15.5),
}
VARS = {"wind": "wind_speed_100m", "zon": "shortwave_radiation", "temp": "temperature_2m"}
VARS_EU = {v: VARS[v] for v in ("wind", "zon")}
LEADS = range(1, 8)


class Limiet(Exception):
    """De bron vraagt om later terug te komen."""


def _get(url, params, pogingen=6, tekst=False, wachttijd=90):
    code = 0
    for n in range(pogingen):
        try:
            r = requests.get(url, params=params, timeout=wachttijd,
                             headers={"User-Agent": "epex-nl-voorspelling/1.1 (+https://github.com/antoingeurts/Epexvoorspeller)"})
        except requests.RequestException:
            if n == pogingen - 1:
                raise
            time.sleep(10 * (n + 1))
            continue
        code = r.status_code
        if code == 429 and n == pogingen - 1:
            raise Limiet(r.text[:200])
        if code == 429 or code >= 500:
            wacht = r.headers.get("Retry-After", "")
            time.sleep(min(int(wacht), 300) if wacht.isdigit() else 35 * (n + 1))
            continue
        if not r.ok:
            raise RuntimeError(f"{url} gaf {r.status_code}: {r.text[:300]}")
        return r.content if tekst else r.json()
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


def _smard(start, eind):
    """Reserve: dezelfde prijzen rechtstreeks bij de Bundesnetzagentur (256 = Nederland), per week."""
    basis = "https://www.smard.de/app/chart_data/256/DE"
    van = pd.Timestamp(start, tz=TZ)
    tot = pd.Timestamp(eind, tz=TZ) + pd.Timedelta(days=1)
    weken = _get(f"{basis}/index_quarterhour.json", {}, pogingen=3)["timestamps"]
    rijen = []
    for w in weken:
        begin = pd.Timestamp(w, unit="ms", tz="UTC")
        if begin < tot and begin + pd.Timedelta(days=8) > van:
            rijen += _get(f"{basis}/256_DE_quarterhour_{w}.json", {}, pogingen=3)["series"]
            time.sleep(0.3)
    s = pd.Series([r[1] for r in rijen], dtype=float, name="prijs",
                  index=pd.to_datetime([r[0] for r in rijen], unit="ms", utc=True)).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[(s.index >= van) & (s.index < tot)]


def _prijs_blok(start, eind):
    params = {"bzn": "NL", "start": str(start), "end": str(eind)}
    try:
        return lees_prijs_json(_get("https://api.energy-charts.info/v2/price", params,
                                    pogingen=2, wachttijd=45))
    except Exception as e:
        print(f"Energy-Charts niet bereikbaar ({type(e).__name__}); prijzen via SMARD")
        return _smard(start, eind)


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
        try:
            s = _prijs_blok(a, b)
        except Exception as e:
            if oud is None:
                raise
            print(f"LET OP: beide prijsbronnen onbereikbaar ({type(e).__name__}); eerder opgehaalde prijzen gebruikt")
            break
        nieuw.append(s.resample("1h").mean().dropna().to_frame("prijs"))
    df = _samen(oud, nieuw)
    _bewaar(df, "prijzen.csv.gz")
    return df["prijs"]


# ---------- gas ----------

def lees_gas_xml(inhoud):
    """Dagprijzen (gewogen beursgemiddelde per gasdag, EUR/MWh) uit de XML van Trading Hub Europe."""
    def getal(t):
        try:
            return float((t or "").strip().replace(",", "."))
        except ValueError:
            return float("nan")
    uit = {}
    for e in ET.fromstring(inhoud).iter():
        d = {c.tag.split("}")[-1]: c.text for c in e}
        if not d.get("Gasday"):
            continue
        p = getal(d.get("VTPDailyAveragePrice"))
        if p != p:  # geen gemiddelde: midden tussen de twee onbalansprijzen
            p = (getal(d.get("PositiveEnergyImbalancePrice"))
                 + getal(d.get("NegativeEnergyImbalancePrice"))) / 2
        uit[pd.Timestamp(d["Gasday"].strip()[:10], tz="UTC")] = p
    return pd.Series(uit, dtype=float, name="gas").dropna().sort_index()


def gasprijs():
    """Duitse beursprijs voor gas (THE). Volgt de Nederlandse TTF op korte afstand en is vrij toegankelijk."""
    oud = _laad("gas.csv.gz")
    vandaag = pd.Timestamp.now(TZ).tz_localize(None).normalize()
    van = pd.Timestamp("2024-01-01")
    if oud is not None and len(oud):
        van = oud.index[-1].tz_localize(None) - pd.Timedelta(days=10)
    nieuw = []
    for a, b in _blokken(van, vandaag, 365):
        s = lees_gas_xml(_get("https://api.tradinghub.eu/api/dataexport/xmlexport/PricesEnergyImbalance",
                              {"startDate": str(a), "endDate": str(b)}, tekst=True))
        nieuw.append(s.to_frame("gas"))
        time.sleep(1)
    df = _samen(oud, nieuw)
    if not len(df):
        raise RuntimeError("Geen gasprijzen ontvangen")
    _bewaar(df, "gas.csv.gz")
    return df["gas"]


# ---------- weer ----------

def _weer(url, plaats, suffixen, extra, vars=VARS, pogingen=6):
    """Eén locatie; valt terug op wind op 120 m als 100 m er niet is."""
    lat, lon = (PLAATSEN | PLAATSEN_EU)[plaats]
    laatste_fout = None
    for wind in ("wind_speed_100m", "wind_speed_120m"):
        namen = {f"{(wind if v == 'wind' else api)}{s}": f"{plaats}_{v}{k}"
                 for v, api in vars.items() for s, k in suffixen}
        try:
            h = _get(url, {"latitude": lat, "longitude": lon, "hourly": ",".join(namen),
                           "wind_speed_unit": "ms", "timeformat": "unixtime",
                           "timezone": "GMT", **extra}, pogingen=pogingen)["hourly"]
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


def weer_buurlanden(minuten=12):
    """Archief en verwachting voor de buurlanden, of None zolang de historie nog niet compleet is.

    De gratis weerdienst heeft een daglimiet. Daarom haalt elke run een stukje op en bewaart dat.
    """
    stop = time.monotonic() + 60 * minuten
    gisteren = pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
    suffixen = [(f"_previous_day{k}", k) for k in LEADS]
    alles, klaar, totaal = {}, 0, (gisteren - pd.Timestamp(START)).days * len(PLAATSEN_EU)
    for plaats in PLAATSEN_EU:
        naam = f"weer_eu_{plaats}.csv.gz"
        df = _laad(naam)
        van = pd.Timestamp(START)
        if df is not None and len(df):
            van = min(df.index[-1].tz_localize(None).normalize(), gisteren) - pd.Timedelta(days=2)
        try:
            for a, b in _blokken(van, gisteren, 90):
                if time.monotonic() > stop:
                    break
                nieuw = _weer("https://previous-runs-api.open-meteo.com/v1/forecast", plaats, suffixen,
                              {"start_date": str(a), "end_date": str(b)}, VARS_EU, pogingen=2)
                df = _samen(df, [nieuw.iloc[:-1]])
                _bewaar(df, naam)
                time.sleep(4 if (b - a).days > 30 else 0.5)
        except (Limiet, RuntimeError, requests.RequestException) as e:
            print(f"Weerdienst stopte ({type(e).__name__}): {str(e)[:150]}")
            stop = 0
        if df is not None:
            alles[plaats] = df
            klaar += (df.index[-1].tz_localize(None) - pd.Timestamp(START)).days
    if len(alles) < len(PLAATSEN_EU) or any(
            d.index[-1].tz_localize(None) < gisteren - pd.Timedelta(days=2) for d in alles.values()):
        print(f"Weer buurlanden: {klaar / totaal:.0%} van de historie binnen, volgende run verder")
        return None
    return pd.concat(alles.values(), axis=1), weer_nu(PLAATSEN_EU, VARS_EU)


def weer_nu(plaatsen=PLAATSEN, vars=VARS):
    """Actuele verwachting voor de komende 10 dagen (plus de afgelopen 2)."""
    return pd.concat([_weer("https://api.open-meteo.com/v1/forecast", p, [("", "")],
                            {"forecast_days": 10, "past_days": 2}, vars) for p in plaatsen], axis=1)
