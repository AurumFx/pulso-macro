"""
AURUM · Modelo 22 · Deriva antes del FOMC
=========================================
Lucca y Moench (2015), "The pre-FOMC announcement drift", Journal of Finance 70(1).

La idea
-------
En 1994-2011 el S&P 500 subia de media casi medio punto en las 24 horas ANTES
del comunicado de la Fed, y ese movimiento explicaba buena parte de toda la
rentabilidad de la bolsa del periodo. Aqui se mide con tu ES de 1 minuto
(Databento, desde 2010) la misma ventana: de 24 horas antes a 5 minutos antes
del comunicado.

Hora del comunicado: antes de abril de 2011, 14:15; de abril de 2011 a 2012,
12:30 los dias con rueda de prensa y 14:15 el resto; desde 2013, 14:00 (hora de Nueva York).

REGLAS DE APROBADO (fijadas ANTES de ver ningun resultado)
---------------------------------------------------------
 Ventana: 24 h que acaban 5 minutos antes del comunicado, contrato del ES con
 mas volumen ese dia. Reuniones programadas (sin conferencias ni reuniones
 de urgencia). Comparacion: la misma ventana de 24 h en todos los demas dias.
 A. Media de los dias FOMC > media del resto, con t de Welch >= 2 (2010-hoy).
 B. Despues de publicarse el paper (2015-hoy): media FOMC > 0 y > media del resto.
 C. Placebo: 10.000 grupos de dias normales del mismo tamaño; p < 0,05.
 Pasa si cumple A, B y C.
 Sin archivo de ES, se hace una version diaria con el S&P 500 desde 1994
 (cierre a cierre del dia FOMC, que incluye la reaccion al comunicado): solo informativa.

Uso:
    python3 deriva_fomc.py --es ESfutures_ohlcv-1m_csv.zst     # con tu archivo de Databento
    python3 deriva_fomc.py                                     # version diaria (informativa)
    python3 deriva_fomc.py --test
Requisitos: pandas, numpy, matplotlib, yfinance; zstandard para leer el .zst
(pip install zstandard).  Contenido educativo, no es asesoramiento.
"""

import argparse
import contextlib
import io
import logging
import os
import re
import sys
import time
import urllib.request
from math import erf, sqrt

import numpy as np
import pandas as pd

CACHE = "datos_cache"
PUBLICACION = pd.Timestamp("2015-01-01")
RUEDA_2011_2012 = {"2011-04-27", "2011-06-22", "2011-11-02", "2012-01-25", "2012-04-25", "2012-06-20",
                   "2012-09-13", "2012-12-12"}
MESES = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                      "September", "October", "November", "December"], 1)}
MINUTOS = {"12:24", "13:54", "14:09"}


# ---------------------------------------------------------------------------
# Fechas del FOMC (paginas oficiales de la Fed)
# ---------------------------------------------------------------------------
def _ssl():
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)"})
    with urllib.request.urlopen(req, timeout=60, context=_ssl()) as r:
        return r.read().decode("utf-8", errors="ignore")


def fechas_fomc():
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, "fechas_fomc.csv")
    if os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400 * 7:
        return pd.to_datetime(pd.read_csv(f)["fecha"]).tolist()
    fechas = set()
    actual = _get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm")
    for d in re.findall(r"/newsevents/pressreleases/monetary(\d{8})a\.htm", actual):
        fechas.add(pd.Timestamp(d))
    años_actual = {int(y) for y in re.findall(r">(\d{4}) FOMC Meetings<", actual)}
    for y in range(1994, min(años_actual) if años_actual else 2021):
        h = _get(f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm")
        for txt in re.findall(r"<h5[^>]*>([^<]+)</h5>", h):
            txt = txt.strip()
            if "Meeting" not in txt or "unscheduled" in txt.lower():
                continue
            m = re.match(r"(\w+) (\d+)(?:-(?:(\w+) )?(\d+))? Meeting", txt)
            if not m:
                continue
            mes = m.group(3) or m.group(1)
            dia = m.group(4) or m.group(2)
            if mes in MESES:
                fechas.add(pd.Timestamp(y, MESES[mes], int(dia)))
        time.sleep(0.3)
    fechas = sorted(fechas)
    pd.DataFrame({"fecha": fechas}).to_csv(f, index=False)
    return fechas


def hora_comunicado(fecha):
    """Minuto (hora de Nueva York) de la barra que cierra 5 minutos antes del comunicado."""
    if fecha >= pd.Timestamp("2013-01-01"):
        return "13:54"                                  # comunicado 14:00
    if fecha.strftime("%Y-%m-%d") in RUEDA_2011_2012:
        return "12:24"                                  # comunicado 12:30
    return "14:09"                                      # comunicado 14:15


# ---------------------------------------------------------------------------
# ES de 1 minuto: se extraen solo los minutos necesarios
# ---------------------------------------------------------------------------
def extraer_es(ruta):
    salida = os.path.join(CACHE, "es_minutos_fomc.csv")
    vol_f = os.path.join(CACHE, "es_volumen_diario.csv")
    if os.path.exists(salida) and os.path.exists(vol_f):
        return pd.read_csv(salida, parse_dates=["fecha"]), pd.read_csv(vol_f, parse_dates=["fecha"])
    import zstandard
    os.makedirs(CACHE, exist_ok=True)
    trozos, vols = [], []
    with open(ruta, "rb") as fh:
        texto = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
        for i, ch in enumerate(pd.read_csv(texto, usecols=["ts_event", "close", "volume", "symbol"],
                                           chunksize=2_000_000)):
            ch = ch[~ch["symbol"].str.contains("-", regex=False)]
            t = pd.to_datetime(ch["ts_event"], utc=True).dt.tz_convert("America/New_York")
            ch = ch.assign(fecha=t.dt.normalize().dt.tz_localize(None), hora=t.dt.strftime("%H:%M"))
            vols.append(ch.groupby(["fecha", "symbol"])["volume"].sum())
            trozos.append(ch.loc[ch["hora"].isin(MINUTOS), ["fecha", "hora", "symbol", "close"]])
            print(f"    trozo {i + 1}: hasta {ch['fecha'].max():%Y-%m-%d}", end="\r")
    print()
    m = pd.concat(trozos).rename(columns={"symbol": "simbolo"})
    v = pd.concat(vols).groupby(level=[0, 1]).sum().reset_index().rename(columns={"symbol": "simbolo"})
    m.to_csv(salida, index=False)
    v.to_csv(vol_f, index=False)
    return m, v


def ventanas_es(m, v, fomc):
    """Rentabilidad (%) de cada ventana de 24 h que acaba en el minuto clave de cada dia."""
    frente = v.sort_values("volume").groupby("fecha").tail(1).set_index("fecha")["simbolo"]
    precio = m.drop_duplicates(["fecha", "hora", "simbolo"]).set_index(["fecha", "hora", "simbolo"])["close"]
    dias = sorted(set(m["fecha"]))
    fset = set(pd.Timestamp(x) for x in fomc)
    filas = []
    for i in range(1, len(dias)):
        d, d0 = dias[i], dias[i - 1]
        if d.weekday() >= 5 or (d - d0).days > 4 or d not in frente.index:
            continue
        es_fomc = d in fset
        hora = hora_comunicado(d) if es_fomc else "13:54"
        s = frente[d]
        try:
            p1, p0 = precio[(d, hora, s)], precio[(d0, hora, s)]
        except KeyError:
            continue
        filas.append({"fecha": d, "fomc": es_fomc, "r": (p1 / p0 - 1) * 100})
    return pd.DataFrame(filas).set_index("fecha")


def ventanas_diarias(fomc):
    import yfinance as yf
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    with open(os.devnull, "w") as nulo, contextlib.redirect_stdout(nulo), contextlib.redirect_stderr(nulo):
        px = yf.download("^GSPC", period="max", progress=False, auto_adjust=False)["Close"].squeeze()
    px.index = pd.to_datetime(px.index).tz_localize(None)
    r = px.pct_change().mul(100).dropna()
    r = r[r.index >= "1994-01-01"]
    fset = set(pd.Timestamp(x) for x in fomc)
    return pd.DataFrame({"r": r, "fomc": [d in fset for d in r.index]})


# ---------------------------------------------------------------------------
# Pruebas estadisticas
# ---------------------------------------------------------------------------
def welch(a, b):
    t = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return t, 1 - 0.5 * (1 + erf(t / sqrt(2)))


def placebo(normal, n, real, veces=10000, semilla=3):
    rng = np.random.default_rng(semilla)
    x = normal.values
    sims = np.array([x[rng.integers(0, len(x), n)].mean() for _ in range(veces)])
    return sims, (np.sum(sims >= real) + 1) / (veces + 1)


def informe(ruta_es):
    print("Descargando fechas del FOMC (Fed)...")
    fomc = fechas_fomc()
    print(f"  {len(fomc)} reuniones programadas desde {fomc[0]:%Y-%m-%d}; ultima: {fomc[-1]:%Y-%m-%d}")
    futuras = [f for f in fomc if f >= pd.Timestamp.today().normalize()]
    R = {"fomc": fomc}
    if ruta_es:
        print("Extrayendo los minutos clave del ES (solo la primera vez; tarda unos minutos)...")
        m, v = extraer_es(ruta_es)
        W = ventanas_es(m, v, fomc)
        fuente = "ES 1 minuto"
    else:
        print("Sin archivo de ES: version diaria con el S&P 500 (informativa).")
        W = ventanas_diarias(fomc)
        fuente = "S&P 500 diario"
    R["W"], R["fuente"] = W, fuente
    f, n = W[W["fomc"]]["r"], W[~W["fomc"]]["r"]
    print(f"\n  {fuente}: {len(f)} dias FOMC y {len(n)} dias normales ({W.index[0]:%Y-%m} a {W.index[-1]:%Y-%m})")
    print("\n" + "=" * 78 + "\n VENTANA DE 24 h ANTES DEL COMUNICADO\n" + "=" * 78)
    filas = []
    for nombre, msk in (("todo", W.index >= W.index[0]), ("hasta 2014", W.index < PUBLICACION),
                        ("2015-hoy", W.index >= PUBLICACION)):
        x = W[msk]
        ff, nn = x[x["fomc"]]["r"], x[~x["fomc"]]["r"]
        t, p = welch(ff, nn)
        filas.append({"tramo": nombre, "dias_FOMC": len(ff), "media_FOMC_%": ff.mean(), "media_resto_%": nn.mean(),
                      "sube_FOMC_%": (ff > 0).mean() * 100, "t_Welch": t, "p": p})
    tab = pd.DataFrame(filas).set_index("tramo")
    print("    " + tab.round(3).to_string().replace("\n", "\n    "))
    R["tab"] = tab

    print("\n" + "=" * 78 + "\n PRUEBAS DE APROBADO (fijadas antes de ver datos)\n" + "=" * 78)
    sims, pp = placebo(n, len(f), f.mean())
    R["sims"], R["pp"] = sims, pp
    A = tab.loc["todo", "media_FOMC_%"] > tab.loc["todo", "media_resto_%"] and tab.loc["todo", "t_Welch"] >= 2
    B = tab.loc["2015-hoy", "media_FOMC_%"] > max(0, tab.loc["2015-hoy", "media_resto_%"])
    C = pp < 0.05
    print(f"  A. Media FOMC > resto con t >= 2 ...... t {tab.loc['todo', 't_Welch']:.2f}   {'PASA' if A else 'FALLA'}")
    print(f"  B. Desde 2015 media > 0 y > resto ...... {tab.loc['2015-hoy', 'media_FOMC_%']:+.3f} % frente a "
          f"{tab.loc['2015-hoy', 'media_resto_%']:+.3f} %   {'PASA' if B else 'FALLA'}")
    print(f"  C. Placebo p < 0,05 ................... p {pp:.4f}   {'PASA' if C else 'FALLA'}")
    veredicto = ("APROBADO" if (A and B and C) else "NO PASA") if ruta_es else "INFORMATIVO (sin ES)"
    print(f"\n  VEREDICTO: {veredicto}")
    R["veredicto"] = veredicto
    años = f.groupby(f.index.year).mean()
    print("\n  Media de la ventana por año (%): " + " · ".join(f"{a}: {x:+.2f}" for a, x in años.items()))
    if futuras:
        print("\n  Proximos comunicados: " + ", ".join(f"{x:%d-%m-%Y}" for x in futuras[:4]))
    return R


def panel(R, ruta, mostrar):
    import matplotlib
    if not mostrar:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BG, INK, MUTE, GRID = "#000000", "#e8eaf0", "#8b93a3", "#1f2530"
    HL, UP, DN = "#ffaa28", "#22c55e", "#ef4444"
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GRID,
                         "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "text.color": INK,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    W, tab = R["W"], R["tab"]
    f = W[W["fomc"]]["r"]
    n = W[~W["fomc"]]["r"]
    fig = plt.figure(figsize=(16, 9.4))
    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.2, left=0.05, right=0.98, top=0.88, bottom=0.07)
    col = UP if R["veredicto"] == "APROBADO" else DN
    fig.text(0.05, 0.955, "AURUM · 22 · DERIVA ANTES DEL FOMC", fontsize=19, weight="bold", color=INK)
    fig.text(0.05, 0.925, f"{R['veredicto']} · {R['fuente']} · media FOMC {tab.loc['todo', 'media_FOMC_%']:+.3f} % frente a "
             f"{tab.loc['todo', 'media_resto_%']:+.3f} % · desde 2015 {tab.loc['2015-hoy', 'media_FOMC_%']:+.3f} % · "
             f"placebo p {R['pp']:.3f}", fontsize=10, color=col, family="DejaVu Sans Mono")

    def tit(ax, t):
        ax.set_title(t, loc="left", color=INK, fontsize=11)

    ax = fig.add_subplot(gs[0, 0])
    ax.bar(f.index, f.values, width=20, color=[UP if x > 0 else DN for x in f.values])
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.axvline(PUBLICACION, color=MUTE, ls="--", lw=0.8)
    ax.set_ylabel("%")
    tit(ax, "Cada reunión: 24 h antes del comunicado (línea: 2015)")

    ax = fig.add_subplot(gs[0, 1])
    cum_f = f.cumsum()
    ax.plot(cum_f.index, cum_f, color=HL, lw=1.6, label="suma de las ventanas FOMC")
    ax.plot(cum_f.index, np.arange(1, len(cum_f) + 1) * n.mean(), color=MUTE, lw=1, ls="--",
            label="lo esperable con días normales")
    ax.axvline(PUBLICACION, color=MUTE, ls="--", lw=0.8)
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylabel("% acumulado")
    tit(ax, "Rentabilidad acumulada solo en las ventanas FOMC")

    ax = fig.add_subplot(gs[1, 0])
    ax.hist(R["sims"], bins=60, color=MUTE, alpha=0.8)
    ax.axvline(f.mean(), color=HL, lw=2, label=f"real {f.mean():+.3f} %")
    ax.axvline(np.percentile(R["sims"], 95), color=DN, ls="--", lw=1, label="percentil 95")
    ax.legend(frameon=False, fontsize=8)
    tit(ax, f"Placebo: grupos de días normales (p {R['pp']:.3f})")

    ax = fig.add_subplot(gs[1, 1])
    años = f.groupby(f.index.year).mean()
    ax.bar(años.index, años.values, color=[UP if x > 0 else DN for x in años.values])
    ax.axhline(n.mean(), color=MUTE, ls="--", lw=1)
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.set_ylabel("% medio por reunión")
    tit(ax, "Media por año (discontinua: día normal)")
    fig.text(0.05, 0.015, "Lucca y Moench (2015). Datos: Fed (calendario FOMC), Databento (ES 1 minuto) / Yahoo. Contenido educativo.",
             fontsize=8, color=MUTE)
    fig.savefig(ruta, dpi=140, facecolor=BG)
    print(f"\nPanel guardado en {ruta}")
    if mostrar:
        plt.show()


def pruebas():
    ok = True

    def check(nombre, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'OK ' if cond else 'MAL'} {nombre} {extra}")

    check("comunicado 2010 a las 14:15 -> minuto 14:09", hora_comunicado(pd.Timestamp("2010-09-21")) == "14:09")
    check("rueda de prensa 2012 a las 12:30 -> minuto 12:24", hora_comunicado(pd.Timestamp("2012-06-20")) == "12:24")
    check("desde 2013 a las 14:00 -> minuto 13:54", hora_comunicado(pd.Timestamp("2019-07-31")) == "13:54")
    dias = pd.bdate_range("2015-01-05", periods=10)
    filas = []
    for i, d in enumerate(dias):
        for h in MINUTOS:
            filas.append({"fecha": d, "hora": h, "simbolo": "ESH5", "close": 100.0 + i})
        filas.append({"fecha": d, "hora": "13:54", "simbolo": "ESM5", "close": 50.0})
    m = pd.DataFrame(filas)
    v = pd.DataFrame({"fecha": list(dias) * 2, "simbolo": ["ESH5"] * 10 + ["ESM5"] * 10,
                      "volume": [1000] * 10 + [10] * 10})
    W = ventanas_es(m, v, [dias[5]])
    check("usa el contrato con mas volumen", np.isclose(W.loc[dias[5], "r"], (105 / 104 - 1) * 100))
    check("marca solo el dia FOMC", W["fomc"].sum() == 1)
    a = pd.Series(np.r_[np.full(50, 1.0), np.full(50, 1.2)])
    t, _ = welch(a, a)
    check("Welch con grupos iguales: t = 0", abs(t) < 1e-9)
    print("\nResultado:", "todo correcto." if ok else "hay algo que revisar.")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--es", help="ruta al .zst de Databento con el ES de 1 minuto")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--sin-ventana", action="store_true")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if pruebas() else 1)
    os.makedirs(CACHE, exist_ok=True)
    R = informe(a.es)
    R["W"].to_csv("deriva_fomc_ventanas.csv", index_label="fecha", date_format="%Y-%m-%d")
    panel(R, "deriva_fomc.png", not a.sin_ventana)


if __name__ == "__main__":
    main()
