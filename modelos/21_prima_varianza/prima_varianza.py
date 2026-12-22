"""
AURUM · Modelo 21 · Prima de riesgo de la varianza
==================================================
Bollerslev, Tauchen y Zhou (2009), "Expected stock returns and variance risk
premia", Review of Financial Studies 22(11).

La idea
-------
El VIX es la volatilidad que el mercado de opciones COBRA para el mes siguiente.
La volatilidad que luego se da de verdad suele ser menor: esa diferencia es la
prima que reciben los vendedores de proteccion.
    PRV = VIX² / 12  -  varianza realizada del S&P 500 en el ultimo mes
Cuando la PRV es alta, el mercado paga mucho por asegurarse: segun el paper,
eso anuncia mejores rentabilidades de la bolsa en los meses siguientes
(sobre todo a 3 meses).

REGLAS DE APROBADO (fijadas ANTES de ver ningun resultado)
---------------------------------------------------------
 Datos mensuales (fin de mes). Objetivo: exceso del S&P 500 sobre la letra a
 3 meses en los 3 meses siguientes (log). Prediccion fuera de muestra desde
 2000-01, ventana creciente desde 1990, referencia: media historica.
 A. R² fuera de muestra > 0 y Clark-West p < 0,05 (errores robustos, 3 retardos).
 B. R² fuera de muestra > 0 en 2000-2012 y en 2013-hoy.
 Pasa si cumple A y B.
 C. Matiza: estar en el S&P solo cuando la prediccion es positiva da mejor
    Sharpe que estar siempre (desde 2000).
 Limite: la varianza realizada se calcula con cierres diarios (el paper usa
 datos de 5 minutos), y el S&P es sin dividendos (el exceso esta algo infravalorado).

Uso:
    python3 prima_varianza.py              # informe + panel (prima_varianza.png)
    python3 prima_varianza.py --test
    python3 prima_varianza.py --sin-ventana
Requisitos: pandas, numpy, matplotlib, yfinance.  Contenido educativo, no es asesoramiento.
"""

import argparse
import contextlib
import hashlib
import logging
import os
import sys
import time
from math import erf, sqrt

import numpy as np
import pandas as pd

_v = tuple(int(x) for x in pd.__version__.split(".")[:2])
FIN_MES = "ME" if _v >= (2, 2) else "M"
CACHE = "datos_cache"
H = 3
INICIO_OOS = pd.Timestamp("2000-01-31")
MITAD = pd.Timestamp("2013-01-01")


def yahoo(tickers, periodo="max"):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, "yh_" + hashlib.md5(",".join(sorted(tickers)).encode()).hexdigest()[:10] + ".csv")
    if os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400:
        return pd.read_csv(f, index_col=0, parse_dates=True)
    import yfinance as yf
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    with open(os.devnull, "w") as nulo, contextlib.redirect_stdout(nulo), contextlib.redirect_stderr(nulo):
        d = yf.download(list(tickers), period=periodo, progress=False, auto_adjust=False)["Close"]
    d.index = pd.to_datetime(d.index).tz_localize(None)
    d.to_csv(f)
    return d


def variables(px, vix, irx):
    """Todo mensual, a fin de mes. Varianzas en %² mensuales."""
    lr = np.log(px).diff() * 100
    rv = (lr ** 2).resample(FIN_MES).sum()                     # varianza realizada del mes
    n = lr.resample(FIN_MES).count()
    rv = rv.where(n >= 15)
    iv = (vix.resample(FIN_MES).last() ** 2) / 12              # varianza implicita del mes siguiente
    prv = iv - rv
    p = px.resample(FIN_MES).last()
    rf = (irx.resample(FIN_MES).last() / 100 / 12).reindex(p.index).ffill()
    mens = np.log(p).diff() - rf.shift(1)                        # exceso del mes t (se apunta en t)
    obj = mens[::-1].rolling(H).sum()[::-1].shift(-1)            # meses t+1 .. t+H, apuntado en t
    return pd.DataFrame({"prv": prv, "iv": iv, "rv": rv, "obj": obj, "mens": mens})


def nw_t(x, lags=H):
    x = np.asarray(x, float)
    n = len(x)
    u = x - x.mean()
    v = u @ u / n
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / n
    return x.mean() / np.sqrt(v / n)


def oos(df):
    filas = []
    for t in df.index[(df.index >= INICIO_OOS) & df["prv"].notna() & df["obj"].notna()]:
        train = df.loc[: t - pd.offsets.MonthEnd(H), ["prv", "obj"]].dropna()   # objetivos ya conocidos en t
        b = np.polyfit(train["prv"], train["obj"], 1)
        filas.append({"t": t, "y": df.loc[t, "obj"], "m": np.polyval(b, df.loc[t, "prv"]), "b": train["obj"].mean(),
                      "prv": df.loc[t, "prv"]})
    return pd.DataFrame(filas).set_index("t")


def evaluar(P):
    r2 = 1 - ((P["y"] - P["m"]) ** 2).sum() / ((P["y"] - P["b"]) ** 2).sum()
    f = (P["y"] - P["b"]) ** 2 - ((P["y"] - P["m"]) ** 2 - (P["b"] - P["m"]) ** 2)
    t = nw_t(f.values)
    return r2 * 100, t, 1 - 0.5 * (1 + erf(t / sqrt(2)))


def informe():
    print("Descargando datos (Yahoo)...")
    d = yahoo(["^GSPC", "^VIX", "^IRX"])
    px, vix, irx = d["^GSPC"].dropna(), d["^VIX"].dropna(), d["^IRX"].dropna()
    df = variables(px, vix, irx)
    df = df[df.index >= "1990-01-31"]
    print(f"  S&P 500 y VIX hasta {px.index[-1]:%Y-%m-%d} · {df['prv'].notna().sum()} meses con PRV")
    print(f"  PRV media {df['prv'].mean():.1f} %² · positiva el {(df['prv'] > 0).mean()*100:.0f} % de los meses")

    P = oos(df)
    tramos = {"2000-hoy": P, "2000-2012": P[P.index < MITAD], "2013-hoy": P[P.index >= MITAD]}
    print("\n" + "=" * 78 + f"\n ¿PREDICE LA PRV EL EXCESO DEL S&P A {H} MESES? (fuera de muestra)\n" + "=" * 78)
    ev = {}
    for k, x in tramos.items():
        r2, t, p = evaluar(x)
        ev[k] = (r2, t, p)
        print(f"  {k:10s}: {len(x)} meses · R² {r2:+.2f} % · Clark-West t {t:.2f}, p {p:.4f}")
    dentro = df[["prv", "obj"]].dropna()
    b_full = np.polyfit(dentro["prv"], dentro["obj"], 1)
    print(f"  (Dentro de muestra 1990-hoy: pendiente {b_full[0]*100:+.3f} pp de exceso a {H} m por cada %² de PRV, "
          f"R² {np.corrcoef(dentro['prv'], dentro['obj'])[0, 1]**2*100:.1f} %)")

    print("\n" + "=" * 78 + "\n PRUEBAS DE APROBADO (fijadas antes de ver datos)\n" + "=" * 78)
    A = ev["2000-hoy"][0] > 0 and ev["2000-hoy"][2] < 0.05
    B = ev["2000-2012"][0] > 0 and ev["2013-hoy"][0] > 0
    print(f"  A. R² > 0 y Clark-West p < 0,05 ...... {'PASA' if A else 'FALLA'}")
    print(f"  B. R² > 0 en las dos mitades ......... {'PASA' if B else 'FALLA'}")
    pos = (P["m"] > 0).astype(float)
    estr = (pos * df["mens"].shift(-1).reindex(P.index)).dropna()
    siempre = df["mens"].shift(-1).reindex(P.index).dropna()
    sh = lambda r: r.mean() / r.std() * np.sqrt(12)
    C = sh(estr) > sh(siempre)
    print(f"  C. Estrategia (S&P solo si predicción > 0): Sharpe {sh(estr):.2f} frente a {sh(siempre):.2f} siempre "
          f"dentro · en bolsa el {pos.mean()*100:.0f} % del tiempo   {'PASA' if C else 'MATIZA'}")
    veredicto = "APROBADO" if (A and B) else "NO PASA"
    print(f"\n  VEREDICTO: {veredicto}")

    print("\n" + "=" * 78 + "\n HOY\n" + "=" * 78)
    ult = df["prv"].dropna().index[-1]
    pct = (df["prv"].dropna() < df.loc[ult, "prv"]).mean() * 100
    pred = np.polyval(b_full, df.loc[ult, "prv"]) * 100
    print(f"  {ult:%Y-%m} (ultimo mes completo): VIX a fin de mes {np.sqrt(df.loc[ult, 'iv'] * 12):.2f} · "
          f"varianza implícita {df.loc[ult, 'iv']:.1f} %² · "
          f"realizada {df.loc[ult, 'rv']:.1f} %² · PRV {df.loc[ult, 'prv']:+.1f} %² (percentil {pct:.0f})")
    print(f"  Exceso esperado del S&P a {H} meses con la PRV de hoy (toda la muestra): {pred:+.2f} %")
    return {"df": df, "P": P, "ev": ev, "veredicto": veredicto, "estr": estr, "siempre": siempre, "pred": pred, "ult": ult}


def panel(S, ruta, mostrar):
    import matplotlib
    if not mostrar:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BG, INK, MUTE, GRID = "#000000", "#e8eaf0", "#8b93a3", "#1f2530"
    HL, UP, DN, PUR, BLU = "#ffaa28", "#22c55e", "#ef4444", "#a77ee6", "#4f8df7"
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GRID,
                         "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "text.color": INK,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    df, P, ev = S["df"], S["P"], S["ev"]
    fig = plt.figure(figsize=(16, 9.4))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.26, left=0.05, right=0.98, top=0.88, bottom=0.07)
    col = UP if S["veredicto"] == "APROBADO" else DN
    fig.text(0.05, 0.955, "AURUM · 21 · PRIMA DE RIESGO DE LA VARIANZA", fontsize=19, weight="bold", color=INK)
    fig.text(0.05, 0.925, f"{S['veredicto']} · R² fuera de muestra {ev['2000-hoy'][0]:+.2f} % (p {ev['2000-hoy'][2]:.3f}) · "
             f"2000-12 {ev['2000-2012'][0]:+.2f} % · 2013-hoy {ev['2013-hoy'][0]:+.2f} % · exceso esperado hoy {S['pred']:+.2f} % a {H} m",
             fontsize=10, color=col, family="DejaVu Sans Mono")

    def tit(ax, t):
        ax.set_title(t, loc="left", color=INK, fontsize=11)

    ax = fig.add_subplot(gs[0, 0:2])
    ax.plot(df.index, df["iv"], color=BLU, lw=0.9, label="varianza implícita (VIX²/12)")
    ax.plot(df.index, df["rv"], color=MUTE, lw=0.9, label="varianza realizada")
    ax.plot(df.index, df["prv"], color=HL, lw=1.3, label="PRV = implícita − realizada")
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.set_ylim(-60, 80)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    ax.set_ylabel("%² mensual")
    tit(ax, "Prima de riesgo de la varianza (recortada a ±60/80)")

    ax = fig.add_subplot(gs[0, 2])
    d = df[["prv", "obj"]].dropna()
    d = d[(d["prv"] > -60) & (d["prv"] < 80)]
    ax.scatter(d["prv"], d["obj"] * 100, s=8, color=BLU, alpha=0.6)
    b = np.polyfit(d["prv"], d["obj"] * 100, 1)
    xs = np.linspace(d["prv"].min(), d["prv"].max(), 10)
    ax.plot(xs, np.polyval(b, xs), color=HL, lw=1.6)
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.set_xlabel("PRV (%²)"); ax.set_ylabel(f"exceso S&P {H} meses siguientes (%)")
    tit(ax, "PRV de hoy frente a la bolsa de después")

    ax = fig.add_subplot(gs[1, 0])
    cum = ((P["y"] - P["b"]) ** 2 - (P["y"] - P["m"]) ** 2).cumsum()
    ax.plot(cum.index, cum, color=HL, lw=1.4)
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.axvline(MITAD, color=MUTE, ls="--", lw=0.8)
    tit(ax, "Ventaja acumulada frente a la media (sube = mejor)")

    ax = fig.add_subplot(gs[1, 1])
    for r, c, lab in ((S["siempre"], MUTE, "siempre en el S&P"), (S["estr"], HL, "solo si la PRV predice > 0")):
        cur = np.exp(r.cumsum())
        ax.plot(cur.index, cur, color=c, lw=1.4, label=f"{lab} (x{cur.iloc[-1]:.2f})")
    ax.legend(frameon=False, fontsize=8)
    tit(ax, "Estrategia desde 2000 (exceso sobre letras)")

    ax = fig.add_subplot(gs[1, 2])
    x = P[P.index >= P.index[-1] - pd.DateOffset(years=6)]
    ax.plot(x.index, x["m"] * 100, color=HL, lw=1.4, label="exceso predicho")
    ax.plot(x.index, x["y"] * 100, color=MUTE, lw=0.9, label="exceso real")
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    tit(ax, f"Últimos 6 años: predicho frente a real ({H} m)")
    fig.text(0.05, 0.015, "Bollerslev, Tauchen y Zhou (2009). Datos: Yahoo (S&P 500, VIX, letra a 3 meses). Contenido educativo.",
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

    idx = pd.bdate_range("1990-01-01", "2020-12-31")
    rng = np.random.default_rng(8)
    px = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))) * 100, index=idx)
    vix = pd.Series(np.sqrt(252) * 1.0, index=idx)                 # vol diaria del 1 % -> VIX ≈ 15,9
    irx = pd.Series(0.0, index=idx)
    df = variables(px, vix, irx)
    check("varianza realizada ≈ 21 dias x 1 %² ≈ 21 %²", abs(df["rv"].median() - 21) < 3, f"({df['rv'].median():.1f})")
    check("varianza implicita = VIX²/12 ≈ 21 %²", abs(df["iv"].median() - 21) < 0.1, f"({df['iv'].median():.1f})")
    lm = np.log(px.resample(FIN_MES).last()).diff()
    t = df.index[200]
    check("el objetivo de t son los meses t+1, t+2 y t+3",
          np.isclose(df.loc[t, "obj"], lm.shift(-1).loc[t] + lm.shift(-2).loc[t] + lm.shift(-3).loc[t]))
    P = oos(df)
    t30 = P.index[30]
    df2 = df.copy()
    df2.loc[df2.index > t30 - pd.offsets.MonthEnd(H), "obj"] = 9.9
    P2 = oos(df2.loc[:t30])
    check("la prediccion de un mes no usa objetivos aun no conocidos", np.isclose(P.loc[t30, "m"], P2.loc[t30, "m"]))
    print("\nResultado:", "todo correcto." if ok else "hay algo que revisar.")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--sin-ventana", action="store_true")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if pruebas() else 1)
    S = informe()
    S["P"].to_csv("prima_varianza_resultados.csv", index_label="fecha", date_format="%Y-%m-%d")
    panel(S, "prima_varianza.png", not a.sin_ventana)


if __name__ == "__main__":
    main()
