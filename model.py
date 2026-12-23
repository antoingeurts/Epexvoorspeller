"""Kenmerken, model en backtest voor de NL day-aheadprijs, 1 t/m 7 dagen vooruit.

Begrippen: L = laatste dag waarvan de prijzen al bekend zijn, k = aantal dagen na L.
"""
import holidays
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from bronnen import LEADS, PLAATSEN, TZ, VARS

HORIZON = 7
QUANTIELEN = (0.1, 0.5, 0.9)
MIN_TRAIN = 200  # dagen
# "vast": fout in euro's telt overal even zwaar. "mee": uitslagen schalen mee met het prijsniveau.
VARIANTEN = ("vast", "mee")


def _per_dag(s, dagen):
    """Uurreeks in UTC -> matrix [dag, uur] in Nederlandse tijd; zomer/wintertijd opgevangen."""
    t = s.index.tz_convert(TZ)
    m = s.groupby([t.tz_localize(None).normalize(), t.hour]).mean().unstack()
    m = m.reindex(index=dagen, columns=range(24))
    # Alleen het ontbrekende uur 02:00 bij de start van de zomertijd invullen.
    if len(m):
        gat = m[2].isna() & m[1].notna() & m[3].notna()
        m.loc[gat, 2] = (m.loc[gat, 1] + m.loc[gat, 3]) / 2
    return m.to_numpy(float, copy=True)


def _windvermogen(v):
    """Ruwe vermogenscurve van een windpark: 0 bij windstil, 1 bij harde wind."""
    return 1 / (1 + np.exp(-(v - 8.5) / 1.7))


def _vul_gaten(P):
    """Vult ontbrekende prijzen voor gebruik als INVOER: buururen, anders zelfde uur van eerder."""
    v = pd.Series(P.ravel()).interpolate(limit=3, limit_area="inside").to_numpy(copy=True).reshape(P.shape)
    leeg = np.isnan(v)
    half = leeg.any(1) & (leeg.sum(1) > 3)
    v[half] = P[half]
    for i in range(len(v)):
        for terug in (7, 1, 2, 3):
            gat = np.isnan(v[i])
            if gat.any() and i >= terug:
                v[i, gat] = v[i - terug, gat]
    return v


class Data:
    """Alle invoer als matrices. weer_live overschrijft het archief vanaf vandaag."""

    def __init__(self, prijs, archief, live=None):
        lokaal = prijs.index.tz_convert(TZ).tz_localize(None).normalize()
        eind = lokaal.max() + pd.Timedelta(days=HORIZON + 1)
        self.dagen = pd.date_range(lokaal.min(), eind, freq="D")
        self.P = _per_dag(prijs, self.dagen)
        self.W = {}
        for pl in PLAATSEN:
            for v in VARS:
                m = np.stack([_per_dag(archief[f"{pl}_{v}{k}"], self.dagen) for k in LEADS], -1)
                if live is not None:
                    nu = _per_dag(live[f"{pl}_{v}"], self.dagen)[..., None]
                    vandaag = pd.Timestamp.now(TZ).tz_localize(None).normalize()
                    toekomst = (self.dagen >= vandaag)[:, None, None]
                    m = np.where(toekomst | np.isnan(m), np.broadcast_to(nu, m.shape), m)
                self.W[pl, v] = _windvermogen(m) if v == "wind" else m
        jaren = range(self.dagen[0].year, self.dagen[-1].year + 1)
        nl, de = holidays.NL(years=jaren), holidays.DE(years=jaren)
        self.vrij_nl = np.array([d.date() in nl for d in self.dagen], float)
        self.vrij_de = np.array([d.date() in de for d in self.dagen], float)
        self.volledig = ~np.isnan(self.P).any(1)
        # Alleen echte prijzen tellen als uitkomst; gevulde prijzen dienen uitsluitend als invoer.
        L = self.laatste
        self.V = self.P.copy()
        self.V[:L + 1] = _vul_gaten(self.P[:L + 1])
        self.gaten = [str(d.date()) for d in self.dagen[:L + 1][~self.volledig[:L + 1]]]
        dag = pd.Series(self.V.mean(1))
        self.schaal = dag.rolling(28, min_periods=7).mean().clip(lower=20).to_numpy()

    @property
    def laatste(self):
        return int(np.flatnonzero(self.volledig)[-1])

    def _gebied(self, v, dag, lead):
        """Gewogen NL- en DE-waarde, vorm [n, 24]."""
        w = {pl: self.W[pl, v][dag, :, lead - 1] for pl in PLAATSEN}
        return (0.45 * w["nlzee"] + 0.55 * w["nlland"], 0.65 * w["denoord"] + 0.35 * w["demidden"])

    def kenmerken(self, L, k, variant="vast"):
        """Kenmerken voor alle uren van dag L+k, met alleen wat op dag L bekend was.

        De verwachting is steeds die van k+1 dagen vooraf: die bestond zeker al. Uitzondering
        is k=7, omdat het archief niet verder teruggaat dan 7 dagen.
        """
        L = np.asarray(L)
        T, n = L + k, len(L)
        lead = min(k + 1, 7)
        week = np.stack([self.V[L - i] for i in range(7)])  # [7, n, 24]
        niveau = week.mean((0, 2))[:, None]
        s = self.schaal[L][:, None] if variant == "mee" else np.ones((n, 1))
        d = self.dagen[T]
        kol = lambda x: np.repeat(np.asarray(x, float).reshape(n, 1), 24, 1)
        X = [np.tile(np.arange(24.0), (n, 1)), kol(d.dayofweek), kol(self.vrij_nl[T]),
             kol(self.vrij_de[T]), kol(np.sin(2 * np.pi * d.dayofyear / 365.25)),
             kol(np.cos(2 * np.pi * d.dayofyear / 365.25)), kol(np.full(n, k)),
             kol(self.dagen[L].dayofweek), kol(niveau), kol(week.std((0, 2))) / s,
             (self.V[L] - niveau) / s, (week.mean(0) - niveau) / s, (self.V[T - 7] - niveau) / s,
             (kol(self.V[L].mean(1)) - niveau) / s, (kol(self.V[T - 7].mean(1)) - niveau) / s]
        for v in VARS:
            doel = self._gebied(v, T, lead)
            ref = [self._gebied(v, L - i, 1) for i in range(7)]
            for g in (0, 1):
                gem = np.mean([r[g] for r in ref], 0)
                X += [doel[g], doel[g] - gem, kol(doel[g].mean(1)), kol((doel[g] - gem).mean(1))]
        return np.stack(X, -1).reshape(n * 24, -1), np.repeat(niveau, 24), np.repeat(s, 24)

    def trainset(self, tot_dag, variant="vast"):
        """Alle voorbeelden waarvan de uitkomst uiterlijk op tot_dag bekend was."""
        X, y, w = [], [], []
        for k in range(1, HORIZON + 1):
            L = np.arange(28, tot_dag - k + 1)
            L = L[self.volledig[L + k]]
            x, niveau, s = self.kenmerken(L, k, variant)
            X.append(x)
            y.append((self.P[L + k].ravel() - niveau) / s)
            w.append(np.repeat(0.5 ** ((tot_dag - L) / 365), 24))  # recente dagen tellen zwaarder
        return np.concatenate(X), np.concatenate(y), np.concatenate(w)


def train(data, tot_dag, variant="vast"):
    X, y, w = data.trainset(tot_dag, variant)
    return [HistGradientBoostingRegressor(
        loss="quantile", quantile=q, learning_rate=0.08, max_iter=180, max_leaf_nodes=31,
        min_samples_leaf=150, l2_regularization=5, max_features=0.5, random_state=1,
    ).fit(X, y, sample_weight=w) for q in QUANTIELEN]


def voorspel(modellen, data, L, k, variant="vast"):
    """Geeft [n, 24, 3]: onderkant, midden, bovenkant."""
    X, niveau, s = data.kenmerken(L, k, variant)
    uit = np.stack([m.predict(X) * s + niveau for m in modellen], -1)
    return np.sort(uit, -1).reshape(len(L), 24, 3)


def controleer_weer(data, L, live=False):
    """Stop liever dan stilletjes zonder weer te voorspellen."""
    dagen = np.arange(L + 1, L + HORIZON + 1) if live else np.arange(max(0, L - 60), L)
    for (pl, v), m in data.W.items():
        gat = np.isnan(m[dagen]).mean()
        if gat > 0.2:
            raise RuntimeError(f"Te weinig weerdata voor {pl}/{v}: {gat:.0%} ontbreekt")


def backtest(data, dagen=180, hertrain=30, variant="vast", log=print):
    """Walk-forward: train op het verleden, voorspel 7 dagen, schuif op, herhaal."""
    eind = data.laatste
    start = max(eind - dagen, MIN_TRAIN)
    if start >= eind:
        raise RuntimeError(f"Te weinig historie: {eind} dagen, minimaal {MIN_TRAIN} nodig")
    rijen = []
    for blok in range(start, eind, hertrain):
        modellen = train(data, blok, variant)
        L = np.arange(blok, min(blok + hertrain, eind))
        for k in range(1, HORIZON + 1):
            l = L[L + k <= eind]
            l = l[data.volledig[l + k]] if len(l) else l
            if not len(l):
                continue
            f = voorspel(modellen, data, l, k, variant)
            rijen.append(pd.DataFrame({
                "bekend_tot": np.repeat(data.dagen[l], 24), "dag": np.repeat(data.dagen[l + k], 24),
                "uur": np.tile(np.arange(24), len(l)), "k": k,
                "laag": f[..., 0].ravel(), "midden": f[..., 1].ravel(), "hoog": f[..., 2].ravel(),
                "werkelijk": data.P[l + k].ravel(), "simpel": data.V[l + k - 7].ravel()}))
        log(f"backtest {variant}: getraind t/m {data.dagen[blok].date()}")
    return pd.concat(rijen, ignore_index=True)


def _benut(g, kolom, n=4):
    """Welk deel van het maximale voordeel haal je door de n goedkoopste uren te kiezen?"""
    w = g["werkelijk"].to_numpy().reshape(-1, 24)
    f = g[kolom].to_numpy().reshape(-1, 24)
    gekozen = np.take_along_axis(w, np.argsort(f, 1, kind="stable")[:, :n], 1).mean(1)
    best = np.sort(w, 1)[:, :n].mean(1)
    return float((w.mean(1) - gekozen).sum() / max((w.mean(1) - best).sum(), 1e-9))


def scores(bt):
    uit = []
    for k, g in bt.sort_values(["k", "bekend_tot", "uur"]).groupby("k"):
        binnen = g["werkelijk"].between(g["laag"], g["hoog"])
        # Marge waarmee de band verruimd (of versmald) moet worden om 80% te halen.
        marge = np.quantile(np.maximum(g["laag"] - g["werkelijk"], g["werkelijk"] - g["hoog"]), 0.8)
        uit.append({"k": int(k), "dagen": len(g) // 24,
                    "mae": float((g["midden"] - g["werkelijk"]).abs().mean()),
                    "mae_simpel": float((g["simpel"] - g["werkelijk"]).abs().mean()),
                    "afwijking": float((g["midden"] - g["werkelijk"]).mean()),
                    "dekking": float(binnen.mean()), "marge": float(marge),
                    "benut": _benut(g, "midden"), "benut_simpel": _benut(g, "simpel")})
    return uit
