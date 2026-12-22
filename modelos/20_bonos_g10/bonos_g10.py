"""
AURUM · Modelo 20 · Pendiente y carry de los bonos del G10
==========================================================
 - Campbell y Shiller (1991), "Yield spreads and interest rate movements",
   Review of Economic Studies 58(3): una curva empinada anuncia que el bono
   largo rendira por encima del corto.
 - Koijen, Moskowitz, Pedersen y Vrugt (2018), "Carry", Journal of Financial
   Economics 127(2): comprar los bonos de los paises con mas carry y vender los
   de menos gana entre paises.

Por que este modelo
-------------------
En el modelo 15 la pendiente 10a - 1a de EE. UU. predijo fuera de muestra el
exceso de rentabilidad del bono a 10 años (R² 14 %, p 0,003). Era solo una
referencia, asi que aqui se valida en OTROS paises con reglas fijadas antes.

Datos y aproximaciones
----------------------
OCDE: rendimiento del bono a 10 años (IRLT) y tipo a 3 meses (IR3TIB; si
falta, el tipo a la vista IRSTCI) de 12 paises, en medias mensuales.
 - Rendimiento mensual del bono a 10 años, en exceso sobre el tipo corto local
   (equivale a un bono con la divisa cubierta):
       r = y/12 - D·Δy + ½·C·Δy² - corto/12   (bono a la par, duracion D y convexidad C)
 - Pendiente = tipo 10 años - tipo 3 meses.
 - Como los datos son medias del mes, la señal se toma con 1 MES DE RETRASO
   (si no, la señal compartiria dias con la rentabilidad que intenta predecir).

REGLAS DE APROBADO (fijadas ANTES de ver ningun resultado)
---------------------------------------------------------
Parte 1 · ¿Predice la pendiente el exceso del bono a 12 meses fuera de EE. UU.?
 Regresion por pais con ventana creciente (minimo 120 meses), prediccion
 fuera de muestra desde 1995-01. Referencia: la media historica de cada pais.
 A. R² fuera de muestra del panel de los 11 paises (sin EE. UU.) > 0 y prueba
    de Clark-West del panel con p < 0,05.
 B. R² fuera de muestra > 0 en al menos 7 de los 11 paises.
 C. R² del panel > 0 en las dos mitades: 1995-2010 y 2011-hoy.
 La parte 1 pasa si cumple A, B y C.
Parte 2 · Carry de bonos entre paises (12 paises)
 Cada mes, largo en los bonos de los 3 paises con mas pendiente y corto en los
 3 con menos, a partes iguales; coste 0,02 % por unidad de giro.
 A. t >= 2 desde 1990.  B. Sharpe > 0 desde 2013.  C. Placebo p < 0,05.
 La parte 2 pasa si cumple A, B y C.

Uso:
    python3 bonos_g10.py               # informe + panel (bonos_g10.png)
    python3 bonos_g10.py --test
    python3 bonos_g10.py --sin-ventana
Requisitos: pandas, numpy, matplotlib.  Contenido educativo, no es asesoramiento.
"""

import argparse
import io
import os
import sys
import time
import urllib.request
from math import erf, sqrt

import numpy as np
import pandas as pd

CACHE = "datos_cache"
PAISES = ["USA", "DEU", "GBR", "JPN", "CAN", "AUS", "NZL", "CHE", "SWE", "NOR", "FRA", "ITA"]
NOMBRES = {"USA": "EE. UU.", "DEU": "Alemania", "GBR": "Reino Unido", "JPN": "Japón", "CAN": "Canadá",
           "AUS": "Australia", "NZL": "N. Zelanda", "CHE": "Suiza", "SWE": "Suecia", "NOR": "Noruega",
           "FRA": "Francia", "ITA": "Italia"}
URL = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_KEI@DF_KEI,4.0/"
       + "+".join(PAISES) + ".M......?startPeriod=1970-01&format=csvfile")
INICIO_OOS = pd.Period("1995-01", "M")
MITAD = pd.Period("2011-01", "M")
INICIO_EST = pd.Period("1990-01", "M")
CORTE = pd.Period("2013-01", "M")
MIN_TRAIN = 120
COSTE = 0.02


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def _ssl():
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def cargar():
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, "ocde_tipos_g10.csv")
    if not (os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400):
        for intento in range(3):                       # la OCDE limita las peticiones: se reintenta
            try:
                req = urllib.request.Request(URL, headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)"})
                with urllib.request.urlopen(req, timeout=200, context=_ssl()) as r:
                    texto = r.read().decode("utf-8")
                break
            except Exception:
                if intento == 2:
                    raise
                time.sleep(30)
        d = pd.read_csv(io.StringIO(texto))
        d = d[d["MEASURE"].isin(["IRLT", "IR3TIB", "IRSTCI"]) & (d["FREQ"] == "M")]
        d.to_csv(f, index=False)
    d = pd.read_csv(f)
    d["p"] = pd.PeriodIndex(d["TIME_PERIOD"], freq="M")
    piv = d.pivot_table(index="p", columns=["MEASURE", "REF_AREA"], values="OBS_VALUE")
    largo = piv["IRLT"].reindex(columns=PAISES) / 100
    corto = piv["IR3TIB"].reindex(columns=PAISES).combine_first(piv["IRSTCI"].reindex(columns=PAISES)) / 100
    return largo, corto


# ---------------------------------------------------------------------------
# Rentabilidades del bono a 10 años a partir de rendimientos
# ---------------------------------------------------------------------------
def duracion_convexidad(y, n=10):
    """Bono a la par con cupón anual = y: duracion modificada y convexidad (vectorizado)."""
    t = np.arange(1, n + 1)[None, :]
    y = np.asarray(y, float)[:, None]
    c = np.where(t == n, 1 + y, y)
    df = (1 + y) ** (-t)
    p = (c * df).sum(1)
    D = (t * c * df).sum(1) / p / (1 + y[:, 0])
    C = (t * (t + 1) * c * df).sum(1) / p / (1 + y[:, 0]) ** 2
    return D, C


def excesos_mensuales(largo, corto):
    """Exceso del mes t (de la media de t-1 a la de t) sobre el tipo corto, por pais."""
    out = {}
    for p in largo.columns:
        y = largo[p]
        ok = y.notna()
        D = pd.Series(np.nan, index=y.index)
        C = pd.Series(np.nan, index=y.index)
        if ok.any():
            d, c = duracion_convexidad(y[ok].values)
            D[ok], C[ok] = d, c
        dy = y.diff()
        out[p] = y.shift(1) / 12 - D.shift(1) * dy + 0.5 * C.shift(1) * dy ** 2 - corto[p].shift(1) / 12
    return pd.DataFrame(out)


def exceso_12m(m):
    """Suma de los 12 meses siguientes (t+1 ... t+12), apuntada en t."""
    return m[::-1].rolling(12).sum()[::-1].shift(-1)


# ---------------------------------------------------------------------------
# Parte 1: pendiente -> exceso a 12 meses, pais a pais, fuera de muestra
# ---------------------------------------------------------------------------
def nw_t(x, lags=12):
    x = np.asarray(x, float)
    n = len(x)
    u = x - x.mean()
    v = u @ u / n
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / n
    return x.mean() / np.sqrt(v / n)


def predicciones(señal, objetivo):
    """señal y objetivo: series de un pais. La señal de t ya lleva el mes de retraso.
    En t solo se usan pares (señal_s, objetivo_s) con s <= t-12 (objetivo ya conocido)."""
    filas = []
    d = pd.concat([señal, objetivo], axis=1, keys=["s", "y"])
    for t in d.index[(d.index >= INICIO_OOS) & d["s"].notna() & d["y"].notna()]:
        train = d.loc[: t - 12].dropna()
        if len(train) < MIN_TRAIN:
            continue
        b = np.polyfit(train["s"], train["y"], 1)
        filas.append({"t": t, "y": d.loc[t, "y"], "m": np.polyval(b, d.loc[t, "s"]), "b": train["y"].mean()})
    return pd.DataFrame(filas).set_index("t") if filas else pd.DataFrame(columns=["y", "m", "b"])


def r2_oos(P):
    return 1 - ((P["y"] - P["m"]) ** 2).sum() / ((P["y"] - P["b"]) ** 2).sum()


def clark_west_panel(Ps):
    """Media por mes del diferencial de Clark-West entre paises, y t robusto."""
    f = []
    for P in Ps.values():
        f.append(((P["y"] - P["b"]) ** 2 - ((P["y"] - P["m"]) ** 2 - (P["b"] - P["m"]) ** 2)).rename(None))
    F = pd.concat(f, axis=1).mean(axis=1).dropna()
    t = nw_t(F.values, 12)
    return t, 1 - 0.5 * (1 + erf(t / sqrt(2)))


# ---------------------------------------------------------------------------
# Parte 2: carry de bonos entre paises
# ---------------------------------------------------------------------------
def carry_bonos(pend_lag, m, n=3, coste=COSTE):
    """pend_lag: pendiente con 1 mes de retraso (fila t). Pesos de t se aplican al exceso de t+1."""
    W = pd.DataFrame(0.0, index=pend_lag.index, columns=pend_lag.columns)
    for t, fila in pend_lag.iterrows():
        fila = fila.dropna()
        if len(fila) >= 2 * n:
            o = fila.sort_values()
            W.loc[t, o.index[-n:]] = 1 / n
            W.loc[t, o.index[:n]] = -1 / n
    pos = W.shift(1)
    r = (pos * m).sum(axis=1, min_count=1) - pos.diff().abs().sum(axis=1) * coste / 100
    r = r.where(pos.abs().sum(axis=1) > 0).dropna()
    return r[r.index >= INICIO_EST], W


def placebo(W, m, veces=2000, semilla=9):
    """Desplaza en el tiempo la matriz de posiciones (conserva su persistencia)."""
    rng = np.random.default_rng(semilla)
    pos = W.shift(1).fillna(0.0).values
    M = m.reindex(W.index).values
    desde = np.argmax(W.index >= INICIO_EST)
    sims = []
    for _ in range(veces):
        k = rng.integers(24, len(pos) - 24)
        p = np.roll(pos, k, axis=0)
        r = np.nansum(p * M, axis=1)
        sel = (np.abs(p).sum(1) > 0) & (np.arange(len(pos)) >= desde)
        r = r[sel]
        sims.append(r.mean() / r.std() * np.sqrt(12) if r.std() > 0 else 0)
    return np.array(sims)


def sharpe(r):
    r = r.dropna()
    return r.mean() / r.std() * np.sqrt(12) if len(r) > 12 and r.std() > 0 else np.nan


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def informe():
    print("Descargando datos (OCDE)...")
    largo, corto = cargar()
    m = excesos_mensuales(largo, corto)
    obj = exceso_12m(m)
    pend = largo - corto
    pend_lag = pend.shift(1)
    print(f"  Bono 10 años y tipo corto de {len(PAISES)} paises hasta {largo.dropna(how='all').index[-1]}")

    print("\n" + "=" * 78 + "\n PARTE 1 · ¿predice la pendiente el exceso del bono a 12 meses? (fuera de muestra)\n" + "=" * 78)
    Ps, filas = {}, []
    for p in PAISES:
        P = predicciones(pend_lag[p], obj[p])
        if len(P) < 60:
            print(f"  {NOMBRES[p]:12s}: sin historia suficiente")
            continue
        Ps[p] = P
        filas.append({"pais": NOMBRES[p], "desde": str(P.index[0]), "meses": len(P), "R2_oos_%": r2_oos(P) * 100,
                      "R2_1995-2010_%": r2_oos(P[P.index < MITAD]) * 100 if (P.index < MITAD).sum() > 24 else np.nan,
                      "R2_2011-hoy_%": r2_oos(P[P.index >= MITAD]) * 100})
    tab = pd.DataFrame(filas).set_index("pais")
    print("    " + tab.round(1).to_string().replace("\n", "\n    "))
    no_us = {k: v for k, v in Ps.items() if k != "USA"}
    pool = pd.concat(no_us.values())
    r2p = r2_oos(pool) * 100
    r2p1 = r2_oos(pool[pool.index < MITAD]) * 100
    r2p2 = r2_oos(pool[pool.index >= MITAD]) * 100
    tcw, pcw = clark_west_panel(no_us)
    positivos = int((tab.drop(index=NOMBRES["USA"], errors="ignore")["R2_oos_%"] > 0).sum())
    print(f"\n  Panel sin EE. UU. ({len(no_us)} paises): R² {r2p:+.1f} % · 1995-2010 {r2p1:+.1f} % · "
          f"2011-hoy {r2p2:+.1f} % · Clark-West t {tcw:.2f}, p {pcw:.4f}")

    print("\n" + "=" * 78 + "\n PRUEBAS DE APROBADO (fijadas antes de ver datos)\n" + "=" * 78)
    A1 = r2p > 0 and pcw < 0.05
    B1 = positivos >= 7
    C1 = r2p1 > 0 and r2p2 > 0
    print(f"  Parte 1 · A. R² panel > 0 y Clark-West p < 0,05 ... {'PASA' if A1 else 'FALLA'}")
    print(f"  Parte 1 · B. R² > 0 en al menos 7 de 11 paises .... {positivos} de {len(no_us)}   {'PASA' if B1 else 'FALLA'}")
    print(f"  Parte 1 · C. R² panel > 0 en las dos mitades ..... {'PASA' if C1 else 'FALLA'}")
    v1 = "APROBADO" if (A1 and B1 and C1) else "NO PASA"

    r, W = carry_bonos(pend_lag, m)
    sims = placebo(W, m)
    sr = sharpe(r)
    p2 = (np.sum(sims >= sr) + 1) / (len(sims) + 1)
    t2 = r.mean() / r.std() * np.sqrt(len(r))
    s13 = sharpe(r[r.index >= CORTE])
    A2, B2, C2 = t2 >= 2, s13 > 0, p2 < 0.05
    print(f"\n  Parte 2 · carry de bonos 3x3 desde {r.index[0]}: {r.mean()*1200:+.2f} %/año, vol "
          f"{r.std()*np.sqrt(12)*100:.1f} %, Sharpe {sr:.2f}")
    print(f"  Parte 2 · A. t >= 2 .............. {t2:5.2f}   {'PASA' if A2 else 'FALLA'}")
    print(f"  Parte 2 · B. Sharpe desde 2013 > 0 {s13:5.2f}   {'PASA' if B2 else 'FALLA'}")
    print(f"  Parte 2 · C. Placebo p < 0,05 .... {p2:5.3f}   {'PASA' if C2 else 'FALLA'}  (percentil 95 placebo "
          f"{np.percentile(sims, 95):.2f})")
    v2 = "APROBADO" if (A2 and B2 and C2) else "NO PASA"
    print(f"\n  VEREDICTO · Parte 1 (pendiente): {v1} · Parte 2 (carry entre paises): {v2}")

    print("\n" + "=" * 78 + "\n HOY\n" + "=" * 78)
    ult = largo.dropna(how="all").index[-1]
    hoy = []
    for p in PAISES:
        d = pd.concat([pend_lag[p], obj[p]], axis=1, keys=["s", "y"]).dropna()
        if len(d) < MIN_TRAIN or pd.isna(pend.loc[ult, p]):
            continue
        b = np.polyfit(d["s"], d["y"], 1)
        hoy.append({"pais": NOMBRES[p], "10a_%": largo.loc[ult, p] * 100, "corto_%": corto.loc[ult, p] * 100,
                    "pendiente_pp": pend.loc[ult, p] * 100,
                    "exceso_esperado_12m_%": np.polyval(b, pend.loc[ult, p]) * 100})
    hoy = pd.DataFrame(hoy).set_index("pais").sort_values("pendiente_pp", ascending=False)
    hoy["cesta"] = ""
    hoy.iloc[:3, -1] = "LARGO"
    hoy.iloc[-3:, -1] = "CORTO"
    print(f"  Datos de {ult} (medias mensuales):")
    print("    " + hoy.round(2).to_string().replace("\n", "\n    "))
    return {"tab": tab, "Ps": Ps, "pool": pool, "r": r, "sims": sims, "v1": v1, "v2": v2, "hoy": hoy,
            "r2p": r2p, "pcw": pcw, "positivos": positivos, "n_no_us": len(no_us), "sr": sr, "p2": p2,
            "pend": pend, "ult": ult}


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------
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
    ts = lambda idx: idx.to_timestamp()
    fig = plt.figure(figsize=(16, 9.4))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.28, left=0.06, right=0.98, top=0.88, bottom=0.07)
    col = UP if "APROBADO" in (S["v1"], S["v2"]) else DN
    fig.text(0.05, 0.955, "AURUM · 20 · PENDIENTE Y CARRY DE BONOS G10", fontsize=19, weight="bold", color=INK)
    fig.text(0.05, 0.925, f"Pendiente: {S['v1']} (R² panel {S['r2p']:+.1f} %, p {S['pcw']:.4f}, {S['positivos']} de "
             f"{S['n_no_us']} países) · Carry entre países: {S['v2']} (Sharpe {S['sr']:.2f}, placebo p {S['p2']:.3f})",
             fontsize=10, color=col, family="DejaVu Sans Mono")

    def tit(ax, t):
        ax.set_title(t, loc="left", color=INK, fontsize=11)

    ax = fig.add_subplot(gs[0, 0])
    t = S["tab"].sort_values("R2_oos_%")
    ax.barh(t.index, t["R2_oos_%"], color=[UP if v > 0 else DN for v in t["R2_oos_%"]])
    ax.axvline(0, color=MUTE, lw=0.6)
    ax.set_xlabel("R² fuera de muestra (%)")
    tit(ax, "Parte 1 · ¿predice la pendiente? país a país")

    ax = fig.add_subplot(gs[0, 1])
    for p, c in (("DEU", HL), ("GBR", PUR), ("JPN", BLU), ("USA", INK)):
        if p in S["Ps"]:
            P = S["Ps"][p]
            cum = ((P["y"] - P["b"]) ** 2 - (P["y"] - P["m"]) ** 2).cumsum()
            ax.plot(ts(P.index), cum, color=c, lw=1.3, label=NOMBRES[p])
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    tit(ax, "Ventaja acumulada frente a la media (sube = mejor)")

    ax = fig.add_subplot(gs[0, 2])
    pend = S["pend"]
    for p, c in (("USA", INK), ("DEU", HL), ("JPN", BLU), ("GBR", PUR)):
        x = pend[p].dropna() * 100
        ax.plot(ts(x.index), x, color=c, lw=1.0, label=NOMBRES[p])
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_ylabel("pp")
    tit(ax, "Pendiente 10 años − 3 meses")

    ax = fig.add_subplot(gs[1, 0])
    r = S["r"]
    cur = (1 + r).cumprod()
    ax.plot(ts(cur.index), cur, color=HL, lw=1.5, label=f"carry de bonos 3x3 (x{cur.iloc[-1]:.2f})")
    ax.axvline(CORTE.to_timestamp(), color=MUTE, ls="--", lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    tit(ax, "Parte 2 · carry entre países (línea: 2013)")

    ax = fig.add_subplot(gs[1, 1])
    ax.hist(S["sims"], bins=50, color=MUTE, alpha=0.8)
    ax.axvline(S["sr"], color=HL, lw=2, label=f"real {S['sr']:.2f}")
    ax.axvline(np.percentile(S["sims"], 95), color=DN, ls="--", lw=1, label="percentil 95")
    ax.legend(frameon=False, fontsize=8)
    tit(ax, f"Placebo de la parte 2 (p {S['p2']:.3f})")

    ax = fig.add_subplot(gs[1, 2])
    h = S["hoy"].iloc[::-1]
    colores = [UP if c == "LARGO" else DN if c == "CORTO" else MUTE for c in h["cesta"]]
    ax.barh(h.index, h["pendiente_pp"], color=colores)
    for i, (k, row) in enumerate(h.iterrows()):
        ax.text(row["pendiente_pp"] + (0.05 if row["pendiente_pp"] >= 0 else -0.05), i,
                f"{row['pendiente_pp']:+.2f} · esp. {row['exceso_esperado_12m_%']:+.1f} %", va="center",
                ha="left" if row["pendiente_pp"] >= 0 else "right", fontsize=7.5, color=INK)
    ax.axvline(0, color=MUTE, lw=0.6)
    lim = max(abs(h["pendiente_pp"]).max() * 2.2, 1)
    ax.set_xlim(-lim, lim)
    tit(ax, f"Hoy ({S['ult']}): pendiente (pp) y exceso esperado")
    fig.text(0.05, 0.015, "Campbell y Shiller (1991); Koijen, Moskowitz, Pedersen y Vrugt (2018). Datos: OCDE (medias mensuales). Contenido educativo.",
             fontsize=8, color=MUTE)
    fig.savefig(ruta, dpi=140, facecolor=BG)
    print(f"\nPanel guardado en {ruta}")
    if mostrar:
        plt.show()


# ---------------------------------------------------------------------------
# Pruebas
# ---------------------------------------------------------------------------
def pruebas():
    ok = True

    def check(nombre, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'OK ' if cond else 'MAL'} {nombre} {extra}")

    D, C = duracion_convexidad([0.05])
    check("duracion de un bono a la par a 10 años al 5 % ≈ 7,72", abs(D[0] - 7.72) < 0.01, f"({D[0]:.2f})")
    idx = pd.period_range("1980-01", periods=480, freq="M")
    y = pd.DataFrame({"X": np.full(480, 0.05)}, index=idx)
    s = pd.DataFrame({"X": np.full(480, 0.05)}, index=idx)
    check("curva plana y quieta: exceso mensual = 0", np.allclose(excesos_mensuales(y, s)["X"].dropna(), 0))
    y2 = y.copy()
    y2.iloc[200:] = 0.06
    m2 = excesos_mensuales(y2, s)["X"]
    exacto = sum(0.05 / 1.06 ** k for k in range(1, 11)) + 1 / 1.06 ** 10 - 1      # precio exacto al 6 %: -7,36 %
    check("si el tipo sube 1 pp, coincide con el precio exacto del bono (duracion + convexidad)",
          abs(m2.iloc[200] - exacto) < 0.0005, f"({m2.iloc[200]*100:.2f} % frente a {exacto*100:.2f} %)")
    rng = np.random.default_rng(4)
    pend = pd.Series(rng.normal(0.01, 0.01, 480), index=idx)
    objetivo = 2 * pend + rng.normal(0, 0.01, 480)
    P = predicciones(pend, objetivo)
    check("con relacion real, R² fuera de muestra > 30 %", r2_oos(P) > 0.3, f"({r2_oos(P)*100:.0f} %)")
    t = P.index[50]
    o2 = objetivo.copy()
    o2[o2.index > t - 12] = 99.0
    P2 = predicciones(pend, o2)
    check("la prediccion de un mes no usa objetivos aun no conocidos", np.isclose(P.loc[t, "m"], P2.loc[t, "m"]))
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
    S["hoy"].to_csv("bonos_g10_hoy.csv")
    panel(S, "bonos_g10.png", not a.sin_ventana)


if __name__ == "__main__":
    main()
