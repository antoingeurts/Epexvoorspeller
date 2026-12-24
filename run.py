"""Startpunt.

  python run.py                    data ophalen, voorspellen, zo nodig backtesten
  python run.py --backtest 365     backtest nu opnieuw, over 365 dagen
  python run.py --demo             alles met verzonnen data (test zonder internet)
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import model as M
from bronnen import TZ

HIER = Path(__file__).parent
PIEKDAGEN = pd.to_datetime(["2026-12-03", "2026-12-04", "2026-12-07"])
DAGNAMEN = ["ma", "di", "wo", "do", "vr", "za", "zo"]


def lees(f):
    return json.loads(f.read_text()) if f.exists() else {}


def schrijf(f, inhoud):
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(inhoud, separators=(",", ":"), allow_nan=False))


def r1(a):
    return [round(float(x), 1) for x in np.ravel(a)]


def doe_backtest(data, dagen, uitmap, demo):
    # Test elke rekenwijze en gebruik degene met de kleinste gemiddelde fout.
    tests = {v: M.backtest(data, dagen, variant=v) for v in data.varianten()}
    fout = {v: float((t["midden"] - t["werkelijk"]).abs().mean()) for v, t in tests.items()}
    variant = min(fout, key=fout.get)
    piek = pd.DataFrame({v: t[t["dag"].isin(PIEKDAGEN)].groupby(["dag", "k"])["midden"].mean() for v, t in tests.items()})
    if len(piek):
        t = tests[variant]
        piek["werkelijk"] = t[t["dag"].isin(PIEKDAGEN)].groupby(["dag", "k"])["werkelijk"].mean()
        print("Piekdagen, daggemiddelde:", piek.round(0).to_string(), sep="\n")
    alarm = None
    if "gas" in tests:
        al = M.backtest_alarm(data, dagen)
        if len(al):
            slaat = al["kans"] >= M.ALARM
            print("Schaarstedagen met kans per dag vooruit:",
                  al[al["schaars"] == 1].pivot_table(index="dag", columns="k", values="kans").round(2).to_string(), sep="\n")
            alarm = [{"k": int(k), "schaars": int(g["schaars"].sum()),
                      "gezien": int((slaat[g.index] & (g["schaars"] == 1)).sum()),
                      "vals": int((slaat[g.index] & (g["schaars"] == 0)).sum()), "dagen": len(g)}
                     for k, g in al.groupby("k")]
            print("Waarschuwing:", *alarm, sep="\n")
    bt = tests[variant]
    print("Gemiddelde fout per rekenwijze:", {v: round(f, 2) for v, f in fout.items()}, "gekozen:", variant)
    bt.to_csv(uitmap / "backtest.csv", index=False, float_format="%.1f")
    ritten = []
    for L, g in bt.groupby("bekend_tot"):
        g = g.sort_values(["k", "uur"])
        ritten.append({"bekend_tot": str(L.date()), "dagen": [str(d.date()) for d in g["dag"].unique()],
                       **{c: r1(g[c]) for c in ("laag", "midden", "hoog", "werkelijk")}})
    s = M.scores(bt)
    schrijf(uitmap / "backtest.json", {
        "gemaakt": pd.Timestamp.now(TZ).isoformat(timespec="minutes"), "demo": demo,
        "variant": variant, "fout_per_variant": fout, "alarm": alarm,
        "van": str(bt["dag"].min().date()), "tot": str(bt["dag"].max().date()),
        "scores": s, "ritten": ritten[-90:]})
    print(pd.DataFrame(s).round(2).to_string(index=False))


def logboek(logfile, data, L, f):
    """Bewaar elke echte voorspelling en reken hem later af tegen de werkelijke prijs."""
    nieuw = pd.DataFrame({
        "bekend_tot": str(data.dagen[L].date()),
        "dag": np.repeat([str(d.date()) for d in data.dagen[L + 1:L + 8]], 24),
        "uur": np.tile(np.arange(24), 7), "k": np.repeat(np.arange(1, 8), 24),
        "midden": f[..., 1].ravel().round(1)})
    oud = pd.read_csv(logfile) if logfile.exists() else nieuw.iloc[:0]
    # Eerste voorspelling per dag telt, latere verversingen niet: zo blijft de score eerlijk.
    log = pd.concat([oud, nieuw], ignore_index=True).drop_duplicates(["bekend_tot", "k", "uur"])
    grens = str((data.dagen[L] - pd.Timedelta(days=180)).date())
    log = log[log["bekend_tot"] >= grens]
    logfile.parent.mkdir(exist_ok=True)
    log.to_csv(logfile, index=False)
    werkelijk = pd.Series(data.P.ravel(), index=pd.MultiIndex.from_product(
        [data.dagen.strftime("%Y-%m-%d"), range(24)]))
    log = log.assign(w=werkelijk.reindex(pd.MultiIndex.from_frame(log[["dag", "uur"]])).to_numpy())
    log = log.dropna(subset=["w"])
    return [{"k": int(k), "dagen": len(g) // 24, "mae": round(float((g["midden"] - g["w"]).abs().mean()), 1)}
            for k, g in log.groupby("k")]


def extra(naam, haal):
    """Aanvullende bron: als die uitvalt, draait het model door zonder."""
    try:
        return haal()
    except Exception as e:
        print(f"LET OP: {naam} niet beschikbaar ({type(e).__name__}: {str(e)[:200]})")
        return None


def melding(uit):
    """Optioneel: pushbericht via ntfy.sh zodra er nieuwe prijzen zijn."""
    kanaal = os.environ.get("NTFY_TOPIC", "").strip()
    if not kanaal:
        return
    d = [x for x in uit["dagen"] if x["bekend"]][-1]
    p = np.array(d["midden"])
    goedkoop = ", ".join(f"{u:02d}:00" for u in sorted(np.argsort(p)[:4]))
    beste = min((x for x in uit["dagen"] if not x["bekend"]), key=lambda x: np.mean(x["midden"]))
    t = pd.Timestamp(beste["dag"])
    tekst = (f"Prijzen {pd.Timestamp(d['dag']):%d-%m}: gemiddeld {p.mean() / 10:.1f} ct/kWh, "
             f"laagste {p.min() / 10:.1f}, hoogste {p.max() / 10:.1f} (kaal).\n"
             f"Goedkoopste uren: {goedkoop}.\n"
             f"Voordeligste dag in de verwachting: {DAGNAMEN[t.dayofweek]} {t:%d-%m}, "
             f"rond {np.mean(beste['midden']) / 10:.1f} ct/kWh.")
    alarm = [x for x in uit["dagen"] if x.get("kans", 0) >= M.ALARM]
    if alarm:
        tekst += "\nLet op, kans op extreem hoge prijzen: " + ", ".join(
            f"{DAGNAMEN[pd.Timestamp(x['dag']).dayofweek]} {pd.Timestamp(x['dag']):%d-%m} ({x['kans']:.0%})" for x in alarm) + "."
    try:
        requests.post(f"https://ntfy.sh/{kanaal}", data=tekst.encode(), timeout=20,
                      headers={"Title": "Stroomprijs"}).raise_for_status()
    except requests.RequestException as e:
        print("Melding niet verstuurd:", type(e).__name__)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--backtest", type=int, default=0, metavar="DAGEN")
    a.add_argument("--demo", action="store_true")
    a = a.parse_args()
    uitmap = HIER / ("demo" if a.demo else "docs")
    uitmap.mkdir(exist_ok=True)

    if a.demo:
        from demo import maak
        prijs, archief, live, gas = maak()
    else:
        from bronnen import gasprijs, prijzen, weer_archief, weer_buurlanden, weer_nu
        prijs, archief, live = prijzen(), weer_archief(), weer_nu()
        gas = extra("gasprijs", gasprijs)
        eu = extra("weer in de buurlanden", weer_buurlanden)
        if eu:
            archief, live = pd.concat([archief, eu[0]], axis=1), pd.concat([live, eu[1]], axis=1)
    data = M.Data(prijs, archief, live, gas)
    L = data.laatste
    if data.gaten:
        print("Dagen met ontbrekende prijzen (aangevuld als invoer):", ", ".join(data.gaten))
    vandaag = pd.Timestamp.now(TZ).tz_localize(None).normalize()
    if data.dagen[L] < vandaag:
        raise RuntimeError(f"Prijzen lopen maar tot {data.dagen[L].date()}; bron heeft vertraging")
    M.controleer_weer(data, L)
    M.controleer_weer(data, L, live=True)

    oud = lees(uitmap / "backtest.json")
    leeftijd = (pd.Timestamp.now(TZ) - pd.Timestamp(oud["gemaakt"])).days if oud else 999
    if a.backtest or leeftijd >= 7 or set(data.varianten()) - set(oud.get("fout_per_variant", {})) \
            or ("gas" in data.varianten() and not oud.get("alarm")):
        doe_backtest(data, a.backtest or 180, uitmap, a.demo)
    test = lees(uitmap / "backtest.json")
    marge = {s["k"]: s["marge"] for s in test["scores"]}
    variant = test.get("variant", "vast")
    if variant not in data.varianten():  # bron tijdelijk weg: val terug op de beste andere rekenwijze
        fout = test["fout_per_variant"]
        variant = min(data.varianten(), key=lambda v: fout.get(v, 1e9))
        print("Teruggevallen op rekenwijze", variant)
    alarm = M.train_alarm(data, L) if "gas" in data.varianten() else None
    kansen = {k: float(M.alarmkans(alarm, data, [L], k)[0]) for k in range(1, 8)} if alarm else {}

    modellen = M.train(data, L, variant)
    f = np.concatenate([voorspeld(modellen, data, L, k, marge, variant) for k in range(1, 8)])
    dagen = []
    for i in range(max(0, int(np.searchsorted(data.dagen, vandaag))), L + 8):
        bekend = i <= L
        rij = {"dag": str(data.dagen[i].date()), "bekend": bekend}
        if bekend:
            rij["midden"] = r1(data.V[i])
        else:
            rij |= dict(zip(("laag", "midden", "hoog"), (r1(f[i - L - 1, :, q]) for q in range(3))))
            kans = kansen.get(i - L)
            if kans is not None and not np.isnan(kans):
                rij["kans"] = round(kans, 2)
        dagen.append(rij)
    vorige = lees(uitmap / "data.json").get("bekend_tot")
    uit = {"bijgewerkt": pd.Timestamp.now(TZ).isoformat(timespec="minutes"), "demo": a.demo,
           "bekend_tot": str(data.dagen[L].date()), "dagen": dagen, "variant": variant, "europa": data.eu,
           "gas": None if gas is None else {"dag": str(gas.index[-1].date()), "prijs": round(float(gas.iloc[-1]), 1)},
           "logboek": logboek((uitmap if a.demo else HIER / "data") / "logboek.csv", data, L, f)}
    schrijf(uitmap / "data.json", uit)
    if not a.demo and vorige != uit["bekend_tot"]:
        melding(uit)
    print(f"Klaar. Prijzen bekend t/m {uit['bekend_tot']}, voorspeld t/m {dagen[-1]['dag']}.")


def voorspeld(modellen, data, L, k, marge, variant):
    f = M.voorspel(modellen, data, np.array([L]), k, variant)
    m = marge.get(k, 0)
    f[..., 0] = np.minimum(f[..., 0] - m, f[..., 1])
    f[..., 2] = np.maximum(f[..., 2] + m, f[..., 1])
    return f


if __name__ == "__main__":
    main()
