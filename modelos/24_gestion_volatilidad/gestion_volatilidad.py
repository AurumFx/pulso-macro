"""
AURUM · Modelo 24 · Exposicion gestionada por volatilidad
=========================================================
 - Moreira y Muir (2017), "Volatility-managed portfolios", Journal of Finance 72(4).
 - Critica: Cederburg, O'Doherty, Wang y Yan (2020), "On the performance of
   volatility-managed portfolios", Journal of Financial Economics 138(1): fuera
   de muestra la mejora suele desaparecer.

La idea
-------
Cuando la volatilidad del ultimo mes ha sido alta, la bolsa no compensa ese
riesgo extra con mas rentabilidad. Por eso conviene llevar MENOS exposicion
tras meses agitados y MAS tras meses tranquilos:
    exposicion del mes siguiente = c / varianza realizada del ultimo mes
La escala c se calcula SOLO con el pasado (ventana creciente), y la exposicion
se limita a 2 veces (lo que se puede hacer con futuros).

REGLAS DE APROBADO (fijadas ANTES de ver ningun resultado)
---------------------------------------------------------
 S&P 500 mensual, exceso sobre la letra a 3 meses, 1970-hoy (c con al menos
 120 meses de historia), coste 0,02 % por unidad de cambio de exposicion.
 A. Alfa frente a estar siempre al 100 % (regresion gestionada = alfa + beta·bolsa)
    > 0 con t >= 2.
 B. Sharpe gestionado > Sharpe de estar siempre dentro en 1970-1999 y en 2000-hoy.
 C. Desde 2013 (despues de la primera version del paper) Sharpe gestionado > siempre dentro.
 Pasa si cumple A, B y C.
 Limite: S&P sin dividendos (afecta por igual a las dos versiones si la exposicion media es ~1).

Uso:
    python3 gestion_volatilidad.py              # informe + panel (gestion_volatilidad.png)
    python3 gestion_volatilidad.py --test
    python3 gestion_volatilidad.py --sin-ventana
Requisitos: pandas, numpy, matplotlib, yfinance.  Contenido educativo, no es asesoramiento.
"""

import argparse
import contextlib
import hashlib
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

_v = tuple(int(x) for x in pd.__version__.split(".")[:2])
FIN_MES = "ME" if _v >= (2, 2) else "M"
CACHE = "datos_cache"
INICIO = pd.Timestamp("1970-01-31")
MITAD = pd.Timestamp("2000-01-01")
PUBLICACION = pd.Timestamp("2013-01-01")
TOPE = 2.0
COSTE = 0.02
MIN_HIST = 120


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


def mensual(px, irx):
    r = px.pct_change()
    rv = (r ** 2).resample(FIN_MES).sum().where(r.resample(FIN_MES).count() >= 15)    # varianza del mes
    p = px.resample(FIN_MES).last()
    rf = (irx.resample(FIN_MES).last() / 100 / 12).reindex(p.index).ffill()
    ex = p.pct_change() - rf.shift(1)                                                 # exceso del mes t
    return pd.DataFrame({"ex": ex, "rv": rv}).dropna()


def gestionar(m, tope=TOPE, coste=COSTE):
    """Exposicion del mes t+1 = c_t / rv_t, con c_t calculado solo con datos hasta t."""
    ex, rv = m["ex"].values, m["rv"].values
    w = np.full(len(m), np.nan)
    for t in range(MIN_HIST, len(m) - 1):
        hist_ex = ex[1:t + 1]                      # excesos ya conocidos
        hist_sc = ex[1:t + 1] / rv[:t]             # cada mes escalado por la varianza del mes anterior
        c = hist_ex.std() / hist_sc.std()          # misma volatilidad que estar siempre dentro
        w[t + 1] = min(c / rv[t], tope)
    w = pd.Series(w, index=m.index)
    giro = w.diff().abs().fillna(0)
    out = pd.DataFrame({"gest": w * m["ex"] - giro * coste / 100, "siempre": m["ex"], "w": w}).dropna()
    return out[out.index >= INICIO]


def sharpe(r):
    return r.mean() / r.std() * np.sqrt(12)


def alfa(g, s):
    X = np.column_stack([np.ones(len(s)), s.values])
    b, *_ = np.linalg.lstsq(X, g.values, rcond=None)
    e = g.values - X @ b
    cov = np.linalg.inv(X.T @ X) * (e @ e / (len(e) - 2))
    return b[0] * 12 * 100, b[0] / np.sqrt(cov[0, 0]), b[1]


def informe():
    print("Descargando datos (Yahoo)...")
    d = yahoo(["^GSPC", "^IRX"])
    m = mensual(d["^GSPC"].dropna(), d["^IRX"].dropna())
    G = gestionar(m)
    print(f"  S&P 500 mensual {m.index[0]:%Y-%m} a {m.index[-1]:%Y-%m} · estrategia desde {G.index[0]:%Y-%m}")
    print("\n" + "=" * 78 + "\n GESTIONADA POR VOLATILIDAD FRENTE A SIEMPRE DENTRO (exceso sobre letras)\n" + "=" * 78)
    filas = []
    for nombre, x in (("1970-hoy", G), ("1970-1999", G[G.index < MITAD]), ("2000-hoy", G[G.index >= MITAD]),
                      ("2013-hoy", G[G.index >= PUBLICACION])):
        a, ta, be = alfa(x["gest"], x["siempre"])
        cg, cs = (1 + x["gest"]).cumprod(), (1 + x["siempre"]).cumprod()
        filas.append({"tramo": nombre, "meses": len(x), "Sharpe_gest": sharpe(x["gest"]), "Sharpe_siempre": sharpe(x["siempre"]),
                      "alfa_%año": a, "t_alfa": ta, "beta": be, "caida_gest_%": (cg / cg.cummax() - 1).min() * 100,
                      "caida_siempre_%": (cs / cs.cummax() - 1).min() * 100, "exposicion_media": x["w"].mean()})
    tab = pd.DataFrame(filas).set_index("tramo")
    print("    " + tab.round(2).to_string().replace("\n", "\n    "))

    print("\n" + "=" * 78 + "\n PRUEBAS DE APROBADO (fijadas antes de ver datos)\n" + "=" * 78)
    A = tab.loc["1970-hoy", "alfa_%año"] > 0 and tab.loc["1970-hoy", "t_alfa"] >= 2
    B = all(tab.loc[k, "Sharpe_gest"] > tab.loc[k, "Sharpe_siempre"] for k in ("1970-1999", "2000-hoy"))
    C = tab.loc["2013-hoy", "Sharpe_gest"] > tab.loc["2013-hoy", "Sharpe_siempre"]
    print(f"  A. Alfa > 0 con t >= 2 ............. {tab.loc['1970-hoy', 'alfa_%año']:+.2f} %/año, t {tab.loc['1970-hoy', 't_alfa']:.2f}   {'PASA' if A else 'FALLA'}")
    print(f"  B. Mejor Sharpe en las dos mitades .. {'PASA' if B else 'FALLA'}")
    print(f"  C. Mejor Sharpe desde 2013 .......... {tab.loc['2013-hoy', 'Sharpe_gest']:.2f} frente a "
          f"{tab.loc['2013-hoy', 'Sharpe_siempre']:.2f}   {'PASA' if C else 'FALLA'}")
    veredicto = "APROBADO" if (A and B and C) else "NO PASA"
    print(f"\n  VEREDICTO: {veredicto}")

    print("\n" + "=" * 78 + "\n HOY\n" + "=" * 78)
    ult = m.index[-1]
    extra = pd.DataFrame({"ex": [0.0], "rv": [np.nan]}, index=[ult + pd.offsets.MonthEnd(1)])
    G_full = gestionar(pd.concat([m, extra]))
    w_sig = G_full["w"].iloc[-1] if len(G_full) else np.nan
    vol_ult = np.sqrt(m["rv"].iloc[-1] * 12) * 100
    print(f"  Volatilidad realizada del S&P en {ult:%Y-%m}: {vol_ult:.1f} % anualizada "
          f"(media historica {np.sqrt(m['rv'] * 12).mean() * 100:.1f} %)")
    print(f"  Exposicion que marca el modelo para el mes siguiente: {w_sig:.2f} veces (1,00 = posicion normal)")
    return {"G": G, "tab": tab, "veredicto": veredicto, "w_sig": w_sig, "m": m}


def panel(S, ruta, mostrar):
    import matplotlib
    if not mostrar:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BG, INK, MUTE, GRID = "#000000", "#e8eaf0", "#8b93a3", "#1f2530"
    HL, UP, DN, BLU = "#ffaa28", "#22c55e", "#ef4444", "#4f8df7"
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GRID,
                         "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "text.color": INK,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    G, tab = S["G"], S["tab"]
    fig = plt.figure(figsize=(16, 9.4))
    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.2, left=0.05, right=0.98, top=0.88, bottom=0.07)
    col = UP if S["veredicto"] == "APROBADO" else DN
    fig.text(0.05, 0.955, "AURUM · 24 · EXPOSICIÓN GESTIONADA POR VOLATILIDAD", fontsize=19, weight="bold", color=INK)
    fig.text(0.05, 0.925, f"{S['veredicto']} · alfa {tab.loc['1970-hoy', 'alfa_%año']:+.2f} %/año (t {tab.loc['1970-hoy', 't_alfa']:.2f}) · "
             f"Sharpe {tab.loc['1970-hoy', 'Sharpe_gest']:.2f} frente a {tab.loc['1970-hoy', 'Sharpe_siempre']:.2f} · "
             f"exposición para el mes siguiente {S['w_sig']:.2f}x", fontsize=10, color=col, family="DejaVu Sans Mono")

    def tit(ax, t):
        ax.set_title(t, loc="left", color=INK, fontsize=11)

    ax = fig.add_subplot(gs[0, 0])
    for k, c, lab in (("siempre", MUTE, "siempre dentro"), ("gest", HL, "gestionada")):
        cur = (1 + G[k]).cumprod()
        ax.plot(cur.index, cur, color=c, lw=1.4, label=f"{lab} (x{cur.iloc[-1]:.1f})")
    ax.set_yscale("log")
    ax.axvline(MITAD, color=MUTE, ls="--", lw=0.8)
    ax.legend(frameon=False, fontsize=8)
    tit(ax, "Crecimiento de 1 (log, exceso sobre letras)")

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(G.index, G["w"], color=BLU, lw=0.8)
    ax.axhline(1, color=MUTE, lw=0.6, ls="--")
    ax.set_ylabel("veces")
    tit(ax, f"Exposición mes a mes (tope {TOPE:.0f}x)")

    ax = fig.add_subplot(gs[1, 0])
    rs = lambda r: r.rolling(60).mean() / r.rolling(60).std() * np.sqrt(12)
    ax.plot(G.index, rs(G["gest"]) - rs(G["siempre"]), color=HL, lw=1.3)
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.axvline(PUBLICACION, color=MUTE, ls="--", lw=0.8)
    tit(ax, "Diferencia de Sharpe a 5 años (gestionada − siempre)")

    ax = fig.add_subplot(gs[1, 1])
    t = tab.iloc[[1, 2, 3]]
    x = np.arange(len(t))
    ax.bar(x - 0.2, t["Sharpe_siempre"], 0.38, color=MUTE, label="siempre dentro")
    ax.bar(x + 0.2, t["Sharpe_gest"], 0.38, color=HL, label="gestionada")
    ax.set_xticks(x); ax.set_xticklabels(t.index)
    ax.legend(frameon=False, fontsize=8)
    tit(ax, "Sharpe por tramo")
    fig.text(0.05, 0.015, "Moreira y Muir (2017); Cederburg y otros (2020). Datos: Yahoo (S&P 500, letra a 3 meses). Contenido educativo.",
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

    idx = pd.date_range("1960-01-31", periods=600, freq=FIN_MES)
    rng = np.random.default_rng(6)
    rv = pd.Series(rng.choice([0.001, 0.004], 600), index=idx)
    ex = pd.Series(np.r_[0, 0.005 + np.sqrt(rv.values[:-1]) * rng.normal(size=599)], index=idx)
    m = pd.DataFrame({"ex": ex, "rv": rv})
    G = gestionar(m, tope=10, coste=0)
    check("si el riesgo extra no se paga, la gestionada mejora el Sharpe", sharpe(G["gest"]) > sharpe(G["siempre"]),
          f"({sharpe(G['gest']):.2f} frente a {sharpe(G['siempre']):.2f})")
    previa = rv.shift(1).reindex(G.index)
    check("tras mes tranquilo, mas exposicion que tras mes agitado",
          G["w"][previa == 0.001].mean() > G["w"][previa == 0.004].mean())
    m2 = m.copy()
    m2.iloc[400:, 0] = 9.9
    G2 = gestionar(m2, tope=10, coste=0)
    check("la exposicion de un mes no usa rentabilidades futuras", np.isclose(G["w"].iloc[200], G2["w"].iloc[200]))
    check("la exposicion nunca supera el tope", gestionar(m)["w"].max() <= TOPE + 1e-12)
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
    S["G"].to_csv("gestion_volatilidad_resultados.csv", index_label="fecha", date_format="%Y-%m-%d")
    panel(S, "gestion_volatilidad.png", not a.sin_ventana)


if __name__ == "__main__":
    main()
