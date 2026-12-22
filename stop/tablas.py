"""Crea las tablas a partir de velas de un minuto. Sirve también para usar las de tu bróker.

Velas: DataFrame con índice en hora de Nueva York y columnas o, h, l, c.
"""
import numpy as np
import pandas as pd

HORA = {"empleo": "08:30", "ipc": "08:30", "fed": "14:00"}
REJILLA = [round(.02 * k, 2) for k in range(0, 101)]
MINUTOS = 60


def leer_mt5(ruta, zona="Europe/Athens"):
    """Exportación de MetaTrader 5 (M1). La mayoría de brókers usan la hora de Atenas; cambia la zona si el tuyo no."""
    d = pd.read_csv(ruta, sep=None, engine="python")
    d.columns = [c.strip("<> ").lower() for c in d.columns]
    i = pd.to_datetime(d["date"].astype(str) + " " + d["time"].astype(str), format="mixed")
    x = pd.DataFrame({k: d[n].astype(float).values for k, n in zip("ohlc", ("open", "high", "low", "close"))},
                     index=pd.DatetimeIndex(i).tz_localize(zona, ambiguous="NaT", nonexistent="NaT"))
    x = x[x.index.notna()]
    x.index = x.index.tz_convert("America/New_York").tz_localize(None)
    return x[~x.index.duplicated()].sort_index()


def recorridos(velas, fechas, minutos=MINUTOS):
    """Recorrido en contra de un comprado y de un vendido en la hora siguiente, en rangos diarios de los 20 días previos."""
    dia = (velas.index + pd.Timedelta(hours=7)).date          # el día empieza a las 17:00 de Nueva York
    g = velas.groupby(dia).agg(h=("h", "max"), l=("l", "min"), n=("h", "size"))
    g = g[g.n >= 600]
    rango = (g.h - g.l).rolling(20).mean().shift(1)
    todas, filas = set().union(*fechas.values()), []
    for hora in sorted(set(HORA.values())):
        for d in sorted(set(velas.index.date)):
            if d.weekday() > 4 or not rango.get(d, 0) > 0:
                continue
            t = pd.Timestamp(f"{d} {hora}")
            w, antes = velas.loc[t:t + pd.Timedelta(minutes=minutos - 1)], velas.loc[t - pd.Timedelta(minutes=5):t - pd.Timedelta(minutes=1)]
            if len(w) < .8 * minutos or not len(antes):
                continue
            p, r = antes.c.iloc[-1], rango[d]
            filas.append({"fecha": d, "hora": hora, "largo": (p - w.l.min()) / r, "corto": (w.h.max() - p) / r, "sin_dato": d not in todas})
    return pd.DataFrame(filas), rango.dropna()


def curvas(z, fechas):
    out = {}
    for dato, f in fechas.items():
        x = z[z.hora == HORA[dato]]
        e, n = x[x.fecha.isin(f)], x[x.sin_dato]
        sup = lambda y: [round(float((y[["largo", "corto"]].values >= q).mean()), 4) for q in REJILLA]
        out[dato] = {"publicaciones": len(e), "con_dato": sup(e), "normal": sup(n)}
    return out
