"""
AURUM · Modelo 15 · Prima a plazo y rentabilidad esperada del bono
==================================================================
 - Adrian, Crump y Moench (2013), "Pricing the term structure with linear
   regressions", Journal of Financial Economics 110(1).            -> ACM
 - Cochrane y Piazzesi (2005), "Bond risk premia", American Economic
   Review 95(1).                                                    -> CP

La idea
-------
El tipo a 10 años tiene dos piezas:
    tipo 10a = media de los tipos cortos que se esperan + PRIMA A PLAZO
La prima es lo que cobra el inversor por prestar a largo en vez de renovar
letras. El modelo ACM la separa con un modelo afín de la curva estimado con
regresiones. El factor CP (una combinación de los forwards de 1 a 5 años)
predice, según el paper, cuánto rendirá el bono por encima de la liquidez el
año siguiente.

Pregunta que se valida: ¿predicen la prima ACM o el factor CP, FUERA DE
MUESTRA, el exceso de rentabilidad a 12 meses del bono cupón cero a 10 años
mejor que su media histórica?

REGLAS DE APROBADO (fijadas ANTES de ver ningun resultado)
---------------------------------------------------------
 Prediccion fuera de muestra desde 1990-01, ventana creciente, reestimando
 cada enero solo con datos disponibles en ese momento.
 A. R² fuera de muestra (Campbell-Thompson) > 0 en 1990-2026 y prueba de
    Clark-West con p < 0,025 (0,05 / 2 señales, Bonferroni).
 B. R² fuera de muestra > 0 en las dos mitades: 1990-2007 y 2008-2026.
 El modelo pasa si la prima ACM o el factor CP cumplen A y B.
 C. Comprobacion de que el codigo esta bien (no es ventaja): la prima ACM
    propia debe correlacionar > 0,9 con la publicada por la Fed de Nueva York.
 D. Matiza: estar en el bono solo cuando la prediccion es positiva debe tener
    mejor Sharpe que estar siempre (desde 1990).
 La pendiente 10a - 1a (Campbell-Shiller) se muestra como referencia.

Datos (gratis):
 - Curva cupon cero de la Fed (Gürkaynak, Sack y Wright), diaria desde 1961:
   https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv
 - Prima ACM publicada por la Fed de Nueva York (solo para la prueba C):
   https://www.newyorkfed.org/medialibrary/media/research/data_indicators/ACMTermPremium.xls

Uso:
    python3 prima_plazo.py              # informe + panel (prima_plazo.png)
    python3 prima_plazo.py --test       # comprueba formulas y mecanica
    python3 prima_plazo.py --sin-ventana
Requisitos: pandas, numpy, matplotlib (y xlrd para leer el .xls de la Fed de NY;
si no esta, se salta la prueba C).  Contenido educativo, no es asesoramiento.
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

_v = tuple(int(x) for x in pd.__version__.split(".")[:2])
FIN_MES = "ME" if _v >= (2, 2) else "M"
CACHE = "datos_cache"
URL_GSW = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
URL_ACM = "https://www.newyorkfed.org/medialibrary/media/research/data_indicators/ACMTermPremium.xls"
INICIO_OOS = "1990-01-01"
MITAD = "2008-01-01"
K = 5                                   # factores de la curva (ACM usa 5)
MATS_RX = list(range(6, 121, 6))        # plazos (meses) para las regresiones ACM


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


def descargar(url, nombre):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, nombre)
    if not (os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400):
        req = urllib.request.Request(url, headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)"})
        with urllib.request.urlopen(req, timeout=180, context=_ssl()) as r:
            open(f, "wb").write(r.read())
    return f


def cargar_gsw():
    f = descargar(URL_GSW, "feds200628.csv")
    lineas = open(f, encoding="utf-8", errors="ignore").read().splitlines()
    i = next(k for k, l in enumerate(lineas) if l.startswith("Date"))
    d = pd.read_csv(io.StringIO("\n".join(lineas[i:])), na_values=["NA", ""])
    d["Date"] = pd.to_datetime(d["Date"])
    return d.set_index("Date").sort_index()


def cargar_acm_nyfed():
    try:
        f = descargar(URL_ACM, "ACMTermPremium.xls")
        x = pd.read_excel(f)
        x["DATE"] = pd.to_datetime(x["DATE"], format="%d-%b-%Y")
        x = x.set_index("DATE")
        return x["ACMTP10"].resample(FIN_MES).last() / 100
    except Exception as e:
        print(f"  (prima publicada por la Fed de NY no disponible: {type(e).__name__}; se salta la prueba C)")
        return None


# ---------------------------------------------------------------------------
# Curva: rendimientos cupón cero de Svensson para cualquier plazo
# ---------------------------------------------------------------------------
def svensson(par, años):
    """Rendimiento cupón cero (compuesto continuo, en %) a 'años' con los parametros GSW."""
    b0, b1, b2, b3 = (par[c].values for c in ("BETA0", "BETA1", "BETA2", "BETA3"))
    t1, t2 = par["TAU1"].values, par["TAU2"].values
    n = np.asarray(años, dtype=float)
    x1 = n[None, :] / t1[:, None]
    f1 = (1 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    with np.errstate(invalid="ignore", divide="ignore"):
        x2 = n[None, :] / t2[:, None]
        f3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
    f3 = np.where(np.isfinite(f3), f3, 0.0)
    b3 = np.nan_to_num(b3)
    return b0[:, None] + b1[:, None] * f1 + b2[:, None] * f2 + b3[:, None] * f3


def curva_mensual(gsw):
    """Rendimientos a fin de mes para 1..120 meses (decimal anual), desde que existe el 10 años."""
    m = gsw.resample(FIN_MES).last()
    m = m[m["SVENY10"].notna()]
    y = svensson(m, np.arange(1, 121) / 12) / 100
    return pd.DataFrame(y, index=m.index, columns=np.arange(1, 121))


# ---------------------------------------------------------------------------
# ACM: modelo afín estimado con regresiones (3 pasos)
# ---------------------------------------------------------------------------
def acm_estimar(Y):
    """Y: T x 120 (decimal anual). Devuelve un dict con todo lo necesario para aplicar el modelo."""
    T = len(Y)
    ym = Y.values / 12                                   # rendimiento por mes
    logp = -ym * np.arange(1, 121)                        # log precio de cada plazo
    r = ym[:, 0]
    Z = Y.values[:, 2:]                                   # plazos 3..120 para los factores
    media = Z.mean(0)
    _, _, Vt = np.linalg.svd(Z - media, full_matrices=False)
    W = Vt[:K].T
    X = (Z - media) @ W                                   # T x K
    # Paso 1: VAR(1) de los factores
    X0, X1 = X[:-1], X[1:]
    D0 = np.column_stack([np.ones(T - 1), X0])
    coef = np.linalg.lstsq(D0, X1, rcond=None)[0]
    mu, Phi = coef[0], coef[1:].T
    V = X1 - mu - X0 @ Phi.T
    Sigma = V.T @ V / (T - 1)
    # Paso 2: excesos de rentabilidad sobre innovaciones y factores
    rx = np.column_stack([logp[1:, n - 2] - logp[:-1, n - 1] - r[:-1] for n in MATS_RX])
    D = np.column_stack([np.ones(T - 1), V, X0])
    G = np.linalg.lstsq(D, rx, rcond=None)[0]             # (1+2K) x N
    a, beta, c = G[0], G[1:1 + K], G[1 + K:].T            # beta: K x N ; c: N x K
    E = rx - D @ G
    s2 = (E ** 2).sum() / E.size
    Bstar = np.array([np.outer(beta[:, i], beta[:, i]).ravel() for i in range(beta.shape[1])])
    BB = np.linalg.inv(beta @ beta.T)
    lam0 = BB @ beta @ (a + 0.5 * (Bstar @ Sigma.ravel() + s2))
    lam1 = BB @ beta @ c
    # Paso 3: tipo corto sobre factores y recursiones de precios
    dd = np.linalg.lstsq(np.column_stack([np.ones(T), X]), r, rcond=None)[0]
    d0, d1 = dd[0], dd[1:]

    def recursion(l0, l1):
        A, B = np.zeros(121), np.zeros((121, K))
        for n in range(120):
            A[n + 1] = A[n] + B[n] @ (mu - l0) + 0.5 * (B[n] @ Sigma @ B[n] + s2) - d0
            B[n + 1] = B[n] @ (Phi - l1) - d1
        return A, B

    A, B = recursion(lam0, lam1)
    Arn, Brn = recursion(np.zeros(K), np.zeros((K, K)))
    return {"media": media, "W": W, "A": A, "B": B, "Arn": Arn, "Brn": Brn}


def acm_aplicar(mod, Y, n=120):
    """Rendimiento ajustado, rendimiento neutral al riesgo y prima a 'n' meses (decimal anual)."""
    X = (Y.values[:, 2:] - mod["media"]) @ mod["W"]
    ajus = -(mod["A"][n] + X @ mod["B"][n]) / n * 12
    neutro = -(mod["Arn"][n] + X @ mod["Brn"][n]) / n * 12
    return pd.DataFrame({"ajustado": ajus, "esperado": neutro, "prima": ajus - neutro}, index=Y.index)


# ---------------------------------------------------------------------------
# Cochrane-Piazzesi y excesos de rentabilidad
# ---------------------------------------------------------------------------
def forwards(Y):
    """y(1) y forwards a 1 año de 2 a 5 años (decimal anual)."""
    y = {n: Y[12 * n] for n in range(1, 6)}
    f = pd.DataFrame({"y1": y[1]})
    for n in range(2, 6):
        f[f"f{n}"] = n * y[n] - (n - 1) * y[n - 1]
    return f


def exceso_12m(Y, n):
    """Comprar el cupón cero a n años, venderlo 12 meses despues (n-1 años), menos el tipo a 1 año.
    Se apunta en la fecha de COMPRA (se conoce 12 meses despues)."""
    return n * Y[12 * n] - (n - 1) * Y[12 * (n - 1)].shift(-12) - Y[12]


def exceso_mensual_10a(Y):
    """Mes siguiente de tener el cupón cero a 10 años menos el tipo a 1 mes (se apunta al final)."""
    lp = lambda m: -Y[m] / 12 * m
    return (lp(119) - lp(120).shift(1) - (Y[1] / 12).shift(1)).dropna()


# ---------------------------------------------------------------------------
# Prediccion fuera de muestra
# ---------------------------------------------------------------------------
def nw_t(x, lags=12):
    x = np.asarray(x, dtype=float)
    n = len(x)
    u = x - x.mean()
    v = u @ u / n
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / n
    return x.mean() / np.sqrt(v / n)


def oos(Y, señales, objetivo):
    """señales: dict nombre -> funcion(Ytrain) que devuelve otra funcion(Yhasta) con la señal
    conocida en cada fecha. Prediccion a 12 meses con ventana creciente; se reestima cada enero."""
    fechas = Y.index[Y.index >= INICIO_OOS]
    fechas = fechas[fechas <= objetivo.dropna().index[-1]]
    pred = {k: pd.Series(np.nan, index=fechas) for k in señales}
    pred["media"] = pd.Series(np.nan, index=fechas)
    cache = {}
    for t in fechas:
        hasta = Y.loc[:t]
        y_ok = objetivo.loc[:t - pd.DateOffset(months=12)].dropna()        # objetivos ya conocidos en t
        pred["media"][t] = y_ok.mean()
        for k, fun in señales.items():
            clave = (k, t.year)
            if clave not in cache:
                cache[clave] = fun(Y.loc[:t])
            s = cache[clave](hasta)
            dtrain = pd.concat([s, objetivo], axis=1, keys=["s", "y"]).loc[y_ok.index].dropna()
            b = np.polyfit(dtrain["s"], dtrain["y"], 1)
            pred[k][t] = np.polyval(b, s.loc[t])
    return pd.DataFrame(pred)


def señal_acm(Ytrain):
    mod = acm_estimar(Ytrain)
    return lambda Yh: acm_aplicar(mod, Yh)["prima"]


def señal_cp(Ytrain):
    """Factor CP: gamma estimado con el exceso medio de 2 a 5 años ya conocido en la fecha de estimacion."""
    f = forwards(Ytrain)
    ex = pd.concat([exceso_12m(Ytrain, n) for n in range(2, 6)], axis=1).mean(axis=1)
    d = pd.concat([f, ex.rename("y")], axis=1).dropna()
    g = np.linalg.lstsq(np.column_stack([np.ones(len(d)), d[f.columns].values]), d["y"].values, rcond=None)[0]
    return lambda Yh: pd.Series(np.column_stack([np.ones(len(Yh)), forwards(Yh).values]) @ g, index=Yh.index)


def señal_pendiente(Ytrain):
    return lambda Yh: Yh[120] - Yh[12]


def evaluar(P, objetivo):
    filas = {}
    y = objetivo.reindex(P.index)
    for k in [c for c in P.columns if c != "media"]:
        for nombre, msk in (("1990-2026", P.index >= INICIO_OOS), ("1990-2007", P.index < MITAD),
                            ("2008-2026", P.index >= MITAD)):
            d = pd.concat([y, P[k], P["media"]], axis=1, keys=["y", "m", "b"])[msk].dropna()
            em, eb = d["y"] - d["m"], d["y"] - d["b"]
            r2 = 1 - (em ** 2).sum() / (eb ** 2).sum()
            fcw = eb ** 2 - (em ** 2 - (d["b"] - d["m"]) ** 2)
            t = nw_t(fcw.values, 12)
            p = 1 - 0.5 * (1 + erf(t / sqrt(2)))
            filas[(k, nombre)] = {"meses": len(d), "R2_oos_%": r2 * 100, "CW_t": t, "CW_p": p}
    return pd.DataFrame(filas).T


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def informe():
    print("Descargando datos (Fed y Fed de Nueva York)...")
    gsw = cargar_gsw()
    Y = curva_mensual(gsw)
    print(f"  Curva mensual: {Y.index[0]:%Y-%m} a {Y.index[-1]:%Y-%m} ({len(Y)} meses)")
    R = {"Y": Y}

    mod = acm_estimar(Y)
    tp = acm_aplicar(mod, Y)
    R["tp"], R["mod"] = tp, mod
    ny = cargar_acm_nyfed()
    print("\n" + "=" * 78 + "\n PRIMA A PLAZO A 10 AÑOS (ACM, toda la muestra)\n" + "=" * 78)
    ult = tp.index[-1]
    print(f"  {ult:%Y-%m}: tipo 10a {Y[120].iloc[-1]*100:.2f} % = esperado {tp['esperado'].iloc[-1]*100:.2f} % "
          f"+ prima {tp['prima'].iloc[-1]*100:+.2f} %")
    pct = (tp["prima"] < tp["prima"].iloc[-1]).mean() * 100
    print(f"  Prima de hoy en el percentil {pct:.0f} de la historia (media {tp['prima'].mean()*100:+.2f} %).")
    for y0, y1 in (("1971", "1990"), ("1990", "2008"), ("2008", "2020"), ("2020", "2030")):
        x = tp["prima"][(tp.index >= y0) & (tp.index < y1)]
        print(f"    {y0}-{min(int(y1) - 1, ult.year)}: prima media {x.mean()*100:+.2f} %")
    if ny is not None:
        cc = pd.concat([tp["prima"], ny], axis=1, keys=["propia", "ny"], sort=True).dropna()
        corr = cc.corr().iloc[0, 1]
        dif = (cc["propia"] - cc["ny"]).abs().mean() * 100
        R["ny"] = ny
        print(f"\n  C. Replica frente a la Fed de NY ({len(cc)} meses): correlacion {corr:.3f}, "
              f"diferencia media {dif:.2f} pp   {'PASA' if corr > 0.9 else 'FALLA'}")
        print(f"     Fed de NY {cc.index[-1]:%Y-%m}: {cc['ny'].iloc[-1]*100:+.2f} % · propia {cc['propia'].iloc[-1]*100:+.2f} %")

    print("\n" + "=" * 78 + "\n ¿PREDICE EL EXCESO A 12 MESES DEL BONO A 10 AÑOS? (fuera de muestra)\n" + "=" * 78)
    print("  Reestimando cada enero desde 1990 solo con datos de ese momento (tarda un poco)...")
    obj = exceso_12m(Y, 10)
    P = oos(Y, {"ACM": señal_acm, "CP": señal_cp, "Pendiente": señal_pendiente}, obj)
    ev = evaluar(P, obj)
    R["P"], R["obj"], R["ev"] = P, obj, ev
    print("  R2_oos > 0: predice mejor que la media historica. CW_p: prueba de Clark-West (unilateral).")
    print("    " + ev.round(3).to_string().replace("\n", "\n    "))

    print("\n" + "=" * 78 + "\n PRUEBAS DE APROBADO (fijadas antes de ver datos)\n" + "=" * 78)
    aprob = {}
    for k in ("ACM", "CP"):
        e = ev.loc[k]
        A = e.loc["1990-2026", "R2_oos_%"] > 0 and e.loc["1990-2026", "CW_p"] < 0.025
        B = e.loc["1990-2007", "R2_oos_%"] > 0 and e.loc["2008-2026", "R2_oos_%"] > 0
        aprob[k] = A and B
        print(f"  {k:4s} A (R2>0 y CW p<0,025): {'PASA' if A else 'FALLA'} · B (las dos mitades): {'PASA' if B else 'FALLA'}")

    m10 = exceso_mensual_10a(Y)
    est = {}
    for k in ("ACM", "CP", "Pendiente"):
        pos = (P[k] > 0).astype(float).reindex(m10.index).shift(1)
        est[k] = (pos * m10).dropna()
    siempre = m10[m10.index > P.index[0]]
    sh = lambda r: r.mean() / r.std() * np.sqrt(12)
    print(f"\n  D. Estar en el bono a 10 años solo si la prediccion es positiva (desde 1990, exceso sobre liquidez):")
    print(f"     siempre en el bono: Sharpe {sh(siempre):.2f} · {siempre.mean()*1200:+.2f} %/año")
    for k, r in est.items():
        print(f"     con {k:9s}: Sharpe {sh(r):.2f} · {r.mean()*1200:+.2f} %/año · en el bono el "
              f"{(P[k] > 0).mean()*100:.0f} % del tiempo")
    R["est"], R["siempre"] = est, siempre

    ok = [k for k, v in aprob.items() if v]
    veredicto = "APROBADO (" + ", ".join(ok) + ")" if ok else "NO PASA"
    print(f"\n  VEREDICTO: {veredicto}")
    R["veredicto"] = veredicto

    print("\n" + "=" * 78 + "\n HOY\n" + "=" * 78)
    for k, fun in (("ACM", señal_acm), ("CP", señal_cp), ("Pendiente", señal_pendiente)):
        s = fun(Y)(Y)
        d = pd.concat([s, obj], axis=1, keys=["s", "y"]).dropna()
        b = np.polyfit(d["s"], d["y"], 1)
        print(f"  Exceso esperado del bono a 10 años en 12 meses según {k:9s}: {np.polyval(b, s.iloc[-1])*100:+.2f} %")
    return R


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------
def panel(R, ruta, mostrar):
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
    Y, tp, P, obj, mod = R["Y"], R["tp"], R["P"], R["obj"], R["mod"]
    fig = plt.figure(figsize=(16, 9.4))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.26, left=0.05, right=0.98, top=0.88, bottom=0.07)
    col = UP if R["veredicto"].startswith("APROBADO") else DN
    fig.text(0.05, 0.955, "AURUM · 15 · PRIMA A PLAZO", fontsize=19, weight="bold", color=INK)
    fig.text(0.05, 0.925, f"{R['veredicto']} · 10 años {Y[120].iloc[-1]*100:.2f} % = esperado "
             f"{tp['esperado'].iloc[-1]*100:.2f} % + prima {tp['prima'].iloc[-1]*100:+.2f} %  ({Y.index[-1]:%Y-%m})",
             fontsize=10, color=col, family="DejaVu Sans Mono")

    def tit(ax, t):
        ax.set_title(t, loc="left", color=INK, fontsize=11)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(Y.index, Y[120] * 100, color=INK, lw=1.2, label="tipo 10 años")
    ax.plot(tp.index, tp["esperado"] * 100, color=BLU, lw=1.2, label="tipos cortos esperados")
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylabel("%")
    tit(ax, "Tipo a 10 años y lo que se espera de la Fed")

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(tp.index, tp["prima"] * 100, color=HL, lw=1.4, label="prima propia")
    if "ny" in R:
        ny = R["ny"].dropna()
        ax.plot(ny.index, ny * 100, color=PUR, lw=0.9, alpha=0.8, label="publicada Fed de NY")
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylabel("%")
    tit(ax, "Prima a plazo a 10 años")

    ax = fig.add_subplot(gs[0, 2])
    y = obj.reindex(P.index) * 100
    ax.plot(y.index, y, color=MUTE, lw=0.9, label="exceso real 12 m")
    for k, c in (("ACM", HL), ("CP", PUR)):
        ax.plot(P.index, P[k] * 100, color=c, lw=1.2, label=f"predicho {k}")
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    ax.set_ylabel("%")
    tit(ax, "Fuera de muestra: predicho frente a real")

    ax = fig.add_subplot(gs[1, 0])
    for k, c in (("ACM", HL), ("CP", PUR), ("Pendiente", BLU)):
        d = pd.concat([y / 100, P[k], P["media"]], axis=1, keys=["y", "m", "b"]).dropna()
        cum = ((d["y"] - d["b"]) ** 2 - (d["y"] - d["m"]) ** 2).cumsum()
        ax.plot(cum.index, cum, color=c, lw=1.4, label=k)
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.axvline(pd.Timestamp(MITAD), color=MUTE, ls="--", lw=0.8)
    ax.legend(frameon=False, fontsize=8)
    tit(ax, "Ventaja acumulada frente a la media (sube = mejor)")

    ax = fig.add_subplot(gs[1, 1])
    cur = (1 + R["siempre"]).cumprod()
    ax.plot(cur.index, cur, color=MUTE, lw=1.3, label=f"siempre en el bono (x{cur.iloc[-1]:.2f})")
    for k, c in (("ACM", HL), ("CP", PUR)):
        cc = (1 + R["est"][k]).cumprod()
        ax.plot(cc.index, cc, color=c, lw=1.3, label=f"{k} (x{cc.iloc[-1]:.2f})")
    ax.legend(frameon=False, fontsize=8)
    tit(ax, "Estar en el bono solo si la predicción es positiva")

    ax = fig.add_subplot(gs[1, 2])
    plazos = np.arange(1, 121)
    X = (Y.values[-1:, 2:] - mod["media"]) @ mod["W"]
    aj = -(mod["A"][1:] + (X @ mod["B"][1:].T).ravel()) / plazos * 12 * 100
    rn = -(mod["Arn"][1:] + (X @ mod["Brn"][1:].T).ravel()) / plazos * 12 * 100
    ax.plot(plazos / 12, Y.iloc[-1].values * 100, color=INK, lw=1.4, label="curva real")
    ax.plot(plazos / 12, rn, color=BLU, lw=1.2, label="tipos esperados")
    ax.fill_between(plazos / 12, rn, aj, color=HL, alpha=0.25, label="prima")
    ax.set_xlabel("años"); ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=8)
    tit(ax, f"Curva de hoy partida en dos ({Y.index[-1]:%Y-%m})")
    fig.text(0.05, 0.015, "ACM (2013) y Cochrane-Piazzesi (2005). Datos: Fed (curva GSW) y Fed de Nueva York. Contenido educativo.",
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

    par = pd.DataFrame({"BETA0": [4.0], "BETA1": [0.0], "BETA2": [0.0], "BETA3": [np.nan], "TAU1": [1.0], "TAU2": [np.nan]})
    check("curva plana al 4 %", np.allclose(svensson(par, [0.5, 5, 10]), 4.0))
    par2 = pd.DataFrame({"BETA0": [5.0], "BETA1": [-2.0], "BETA2": [1.0], "BETA3": [0.5], "TAU1": [2.0], "TAU2": [8.0]})
    check("plazo cero -> beta0 + beta1", abs(svensson(par2, [1e-6])[0, 0] - 3.0) < 1e-4)
    # Curva sintetica generada con un modelo afin de 2 factores con prima CONOCIDA y variable;
    # ACM (estimado solo con los rendimientos) debe recuperarla.
    rng = np.random.default_rng(1)
    T, k = 4000, 2                                         # muestra larga: el sesgo de nivel desaparece
    Phi = np.array([[0.985, 0.0], [0.0, 0.90]])
    Sig = np.diag([0.0015, 0.006]) ** 2 / 144              # shocks en unidades mensuales
    l0 = np.array([-0.0006, 0.0])
    l1 = np.array([[0.0, 0.0], [0.0, -0.08]])
    d0, d1 = 0.04 / 12, np.array([1 / 12, 1 / 12])
    x = np.zeros((T, k))
    for t in range(1, T):
        x[t] = x[t - 1] @ Phi.T + rng.multivariate_normal(np.zeros(k), Sig * 144)
    x = x / 1.0

    def rec(L0, L1):
        A, B = np.zeros(121), np.zeros((121, k))
        for n in range(120):
            A[n + 1] = A[n] + B[n] @ (-L0) + 0.5 * B[n] @ Sig @ B[n] - d0
            B[n + 1] = B[n] @ (Phi - L1) - d1
        return A, B

    A, B = rec(l0, l1)
    A0, B0 = rec(np.zeros(k), np.zeros((k, k)))
    idx = pd.date_range("1700-01-31", periods=T, freq=FIN_MES)
    Y = pd.DataFrame({n: -(A[n] + x @ B[n]) / n * 12 for n in range(1, 121)}, index=idx)
    verdad = Y[120] - pd.Series(-(A0[120] + x @ B0[120]) / 120 * 12, index=idx)
    Y = Y + rng.normal(0, 2e-5, Y.shape)                    # error de medida de 0,2 pb
    mod = acm_estimar(Y)
    ap = acm_aplicar(mod, Y)
    err = (ap["ajustado"] - Y[120]).abs().max()
    check("ACM reproduce el 10 años (error < 10 pb)", err < 0.0010, f"(máx {err*1e4:.1f} pb)")
    c = np.corrcoef(ap["prima"], verdad)[0, 1]
    eabs = (ap["prima"] - verdad).abs().mean()
    check("recupera una prima conocida (corr > 0,9 y error medio < 25 pb)", c > 0.9 and eabs < 0.0025,
          f"(corr {c:.2f}, error {eabs*1e4:.1f} pb, prima media real {verdad.mean()*1e4:+.0f} pb)")
    Yp = pd.DataFrame(0.05, index=Y.index, columns=range(1, 121))
    check("curva plana y quieta: exceso 12 m = 0", np.allclose(exceso_12m(Yp, 10).dropna(), 0))
    s1 = señal_cp(Y.iloc[:300])(Y.iloc[:300])
    s2 = señal_cp(Y.iloc[:300])(Y)
    check("la señal de una fecha no depende de datos posteriores", np.allclose(s1, s2.iloc[:300]))
    print("\nResultado:", "todo correcto." if ok else "hay algo que revisar.")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--sin-ventana", action="store_true")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if pruebas() else 1)
    R = informe()
    out = pd.concat([R["Y"][120].rename("tipo_10a"), R["tp"]], axis=1)
    out.to_csv("prima_plazo_resultados.csv", index_label="fecha", date_format="%Y-%m-%d")
    panel(R, "prima_plazo.png", not a.sin_ventana)


if __name__ == "__main__":
    main()
