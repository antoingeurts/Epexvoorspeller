"""Verzonnen prijzen en weer, om de code zonder internet te testen. Zegt niets over nauwkeurigheid."""
import numpy as np
import pandas as pd

from bronnen import LEADS, PLAATSEN, PLAATSEN_EU, TZ


def _ar(rng, n, rho):
    x, e = np.zeros(n), rng.normal(size=n) * np.sqrt(1 - rho**2)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    return x


def maak(dagen=700, zaad=3):
    rng = np.random.default_rng(zaad)
    nu = pd.Timestamp.now(TZ).normalize()
    t = pd.date_range((nu - pd.Timedelta(days=dagen)).tz_convert("UTC"),
                      (nu + pd.Timedelta(days=9)).tz_convert("UTC"), freq="1h", inclusive="left")
    lok, n = t.tz_convert(TZ), len(t)
    seizoen = np.cos(2 * np.pi * (lok.dayofyear - 15) / 365)
    gedeeld, wolk = _ar(rng, n, .985), _ar(rng, n, .98)
    zonstand = np.clip(np.sin((lok.hour - 6 + .5) / 12 * np.pi), 0, None) * (450 - 330 * seizoen)
    echt = {}
    alle = [*PLAATSEN, *PLAATSEN_EU]
    for p in alle:
        echt[p, "wind"] = np.clip(8 + 1.5 * seizoen + 3.2 * (.85 * gedeeld + .5 * _ar(rng, n, .97)), 0, 30)
        echt[p, "zon"] = zonstand * np.clip(.65 + .3 * wolk, .1, 1.1)
        echt[p, "temp"] = 10 - 8 * seizoen + 3 * _ar(rng, n, .99)
    archief, live = {}, {}
    for (p, v), x in echt.items():
        schaal = {"wind": .45, "zon": .06 * x, "temp": .4}[v]
        ruis = _ar(rng, n, .95)
        for k in LEADS:
            archief[f"{p}_{v}{k}"] = np.clip(x + schaal * k * ruis, 0 if v != "temp" else -40, None)
        live[f"{p}_{v}"] = x
    wind = sum(1 / (1 + np.exp(-(echt[p, "wind"] - 8.5) / 1.7)) for p in alle) / len(alle)
    zon = echt["nlland", "zon"] / 800
    vraag = 12 * np.sin((lok.hour - 8) / 24 * 4 * np.pi) + 10 * (lok.dayofweek < 5)
    prijs = 95 + 12 * _ar(rng, n, .999) + vraag - 75 * wind - 110 * zon + 5 * _ar(rng, n, .8)
    gasdag = pd.date_range(t[0].normalize(), nu.tz_convert("UTC").normalize(), freq="D")
    gas = pd.Series(35 + 8 * _ar(rng, len(gasdag), .98), gasdag)
    prijs = np.where((wind < .22) & (zon < .1) & (lok.dayofweek < 5), prijs * 3, prijs)
    s = pd.Series(prijs, t)
    bekend = nu + pd.Timedelta(days=2 if pd.Timestamp.now(TZ).hour >= 13 else 1)
    hist = t < nu
    return s[t < bekend], pd.DataFrame(archief, t)[hist], pd.DataFrame(live, t)[t >= nu - pd.Timedelta(days=2)], gas
