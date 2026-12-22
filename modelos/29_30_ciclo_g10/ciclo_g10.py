"""
AURUM · Modelos 29 y 30 · Termómetro del ciclo y alarma de paro en el G10
========================================================================
 - Hamilton (1989), "A new approach to the economic analysis of nonstationary
   time series and the business cycle", Econometrica 57(2): la economía alterna
   entre dos regímenes (expansión y recesión) que no se ven, pero se pueden
   inferir con probabilidades a partir de los datos.
 - Chauvet y Piger (2008), "A comparison of the real-time performance of
   business cycle dating methods", JBES 26(1): con indicadores mensuales de
   actividad, el modelo de regímenes fecha las recesiones de EE. UU. meses antes
   que el NBER.
 - Sahm (2019), "Direct stimulus payments to individuals", Brookings: cuando la
   media de 3 meses del paro sube 0,5 puntos sobre su mínimo de los 12 meses
   anteriores, la economía ya está en recesión.

Para qué sirven
---------------
El modelo 28 (la curva) mira lejos. Estos dos responden a otra pregunta:
¿estamos YA en recesión? Lo hacen con datos mensuales, antes de que el PIB lo
confirme (el PIB necesita dos trimestres negativos y se publica tarde).

Datos (OCDE, KEI, mensual, desestacionalizado)
----------------------------------------------
 - Producción industrial (PRVM), volumen de ventas minoristas (TOVM), tasa de
   paro (UNEMP). PIB trimestral (B1GQ_Q) solo para fechar recesiones.
 - Recesión: trimestre con PIB negativo y también negativo el anterior o el
   siguiente (la misma regla del modelo 28).

Modelo 29 · Termómetro (regímenes de Markov)
 Indicador compuesto del mes: media de los componentes disponibles de
   producción: 100·ln(IP_t / IP_t-3) / desviación típica
   ventas:     100·ln(RS_t / RS_t-3) / desviación típica
   paro:       -(u_t - u_t-3) / desviación típica
 (desviaciones típicas de la muestra de estimación; compuesto recortado a ±4
 para que 2020 no deforme el modelo). Modelo de Hamilton con 2 regímenes,
 medias distintas y varianza común, estimado por EM. Se reestima cada enero con
 los datos hasta diciembre anterior; durante el año solo filtra (cada mes usa
 solo datos pasados). Fuera de muestra desde 1995-01 (mínimo 120 meses).
 Señal: P(recesión) >= 0,5 dos meses seguidos. Se conoce 2 meses después del
 mes al que se refiere (retraso de publicación de producción y ventas).
 Países con al menos 2 de las 3 series: EE. UU., Canadá, Alemania, Francia,
 Reino Unido, Italia, Japón, Noruega, Suecia y Suiza.

Modelo 30 · Alarma de paro (regla de Sahm, umbral fijo 0,50 pp)
 Indicador = media de 3 meses del paro - mínimo de esa media en los 12 meses
 anteriores. Señal: indicador >= 0,50. Se conoce 1 mes después.
 Países con paro mensual: los anteriores sin Suiza y con Australia.

REGLAS DE APROBADO (fijadas ANTES de ver ningún resultado; iguales para los dos)
-----------------------------------------------------------------------------
 Episodio de recesión: meses seguidos en recesión que empiezan en s >= 1996-01.
 El PIB lo confirma en c = s + 7 (fin del segundo trimestre negativo + 2 meses).
 A. AUC (desde 1995) del indicador frente al estado actual (en recesión o no)
    >= 0,80.
 B. Detección temprana: en al menos el 60 % de los episodios hay señal en algún
    mes m entre s-6 y el último mes cuya señal se conoce antes de c
    (29: m <= s+4; 30: m <= s+5).
 C. Falsas alarmas: tramos de señal (desde 1995) que no tocan ningún episodio
    ampliado [s-6, fin+6] <= 1/3 del total de tramos.
 Cada modelo pasa si cumple A, B y C.

Uso:
    python3 ciclo_g10.py               # informe + panel (ciclo_g10.png)
    python3 ciclo_g10.py --test
    python3 ciclo_g10.py --sin-ventana
Si existe ../28_recesion_curva/recesion_curva_hoy.csv, el panel añade la
probabilidad de recesión a 12 meses por la curva (monitor conjunto).
Requisitos: pandas, numpy, matplotlib.  Contenido educativo, no es asesoramiento.
"""

import argparse
import io
import os
import sys
import time
import urllib.request
from math import exp, log, pi, sqrt

import numpy as np
import pandas as pd

CACHE = "datos_cache"
PAISES = ["USA", "CAN", "DEU", "FRA", "GBR", "ITA", "JPN", "NOR", "SWE", "CHE", "AUS"]
NOMBRES = {"USA": "EE. UU.", "DEU": "Alemania", "GBR": "Reino Unido", "JPN": "Japón", "CAN": "Canadá",
           "AUS": "Australia", "NZL": "N. Zelanda", "CHE": "Suiza", "SWE": "Suecia", "NOR": "Noruega",
           "FRA": "Francia", "ITA": "Italia"}
P_MS = ["USA", "CAN", "DEU", "FRA", "GBR", "ITA", "JPN", "NOR", "SWE", "CHE"]
P_SAHM = ["USA", "CAN", "DEU", "FRA", "GBR", "ITA", "JPN", "NOR", "SWE", "AUS"]
URL_KEI = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_KEI@DF_KEI,4.0/"
           + "+".join(PAISES) + "......?startPeriod=1955-01&format=csvfile")
INICIO_OOS = pd.Period("1995-01", "M")
INICIO_EPI = pd.Period("1996-01", "M")
UMBRAL_SAHM = 0.50
RECORTE = 4.0
CSV_CURVA = os.path.join("..", "28_recesion_curva", "recesion_curva_hoy.csv")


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


def cargar_kei():
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, "kei_ciclo.csv")
    if not (os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400):
        for intento in range(3):                       # la OCDE limita las peticiones: se reintenta
            try:
                req = urllib.request.Request(URL_KEI, headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)"})
                with urllib.request.urlopen(req, timeout=300, context=_ssl()) as r:
                    texto = r.read()
                break
            except Exception:
                if intento == 2:
                    raise
                time.sleep(30)
        d = pd.read_csv(io.BytesIO(texto))
        d = d[d["MEASURE"].isin(["B1GQ_Q", "UNEMP", "PRVM", "TOVM"])]
        d.to_csv(f, index=False)
    return pd.read_csv(f)


def series(d):
    q = d[(d["MEASURE"] == "B1GQ_Q") & (d["FREQ"] == "Q") & (d["TRANSFORMATION"] == "G1")].copy()
    q["p"] = pd.PeriodIndex(q["TIME_PERIOD"].str.replace("-Q", "Q"), freq="Q")
    pib = q.pivot_table(index="p", columns="REF_AREA", values="OBS_VALUE")
    m = d[(d["FREQ"] == "M") & (((d["MEASURE"] == "UNEMP") & (d["UNIT_MEASURE"] == "PT_LF"))
                                | (d["MEASURE"].isin(["PRVM", "TOVM"]) & (d["UNIT_MEASURE"] == "IX")))].copy()
    m["p"] = pd.PeriodIndex(m["TIME_PERIOD"], freq="M")
    piv = m.pivot_table(index="p", columns=["MEASURE", "REF_AREA"], values="OBS_VALUE")
    idx = pd.period_range(piv.index.min(), piv.index.max(), freq="M")
    piv = piv.reindex(idx)
    medidas = set(piv.columns.get_level_values(0))
    g = lambda k: piv[k] if k in medidas else pd.DataFrame(index=idx)
    return pib, g("PRVM"), g("TOVM"), g("UNEMP")


def recesion_trimestral(g):
    neg = (g < 0).astype(float).where(g.notna())
    ant, sig = neg.shift(1), neg.shift(-1)
    rec = ((neg == 1) & ((ant == 1) | (sig == 1))).astype(float)
    return rec.mask(neg.isna() | ((neg == 1) & (ant != 1) & sig.isna()))


def a_meses(rq):
    idx = pd.period_range(rq.index[0].asfreq("M", "s"), rq.index[-1].asfreq("M", "e"), freq="M")
    return pd.DataFrame(rq.reindex(idx.asfreq("Q")).values, index=idx, columns=rq.columns)


# ---------------------------------------------------------------------------
# Modelo 29 · Hamilton (2 regímenes) por EM
# ---------------------------------------------------------------------------
def _dens(y, mu, s2):
    return exp(-0.5 * (y - mu) ** 2 / s2) / sqrt(2 * pi * s2)


def filtrar(y, par):
    """Probabilidades filtradas P(recesión_t | y_1..t). y puede tener NaN (sin información)."""
    mu0, mu1, s2, p00, p11 = par
    x0 = (1 - p11) / (2 - p00 - p11)                 # probabilidad estacionaria de expansión
    x1 = 1 - x0
    T = len(y)
    out = np.empty(T)
    pred = np.empty((T, 2))
    filt = np.empty((T, 2))
    ll = 0.0
    for t in range(T):
        v = y[t]
        q0 = x0 * p00 + x1 * (1 - p11)
        q1 = 1 - q0
        pred[t, 0], pred[t, 1] = q0, q1
        if v == v:                                    # no es NaN
            e0, e1 = q0 * _dens(v, mu0, s2), q1 * _dens(v, mu1, s2)
            tot = e0 + e1
            if not tot > 0:
                e0, e1, tot = q0, q1, 1.0
            else:
                ll += log(tot)
            x0, x1 = e0 / tot, e1 / tot
        else:
            x0, x1 = q0, q1
        filt[t, 0], filt[t, 1] = x0, x1
        out[t] = x1
    return out, filt, pred, ll


def em_hamilton(y, par=None, iters=300, tol=1e-7):
    """Estima (mu_exp, mu_rec, var, p00, p11). Régimen 1 = el de media más baja."""
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    yo = y[ok]
    if par is None:
        m, s = yo.mean(), yo.std()
        par = (m + 0.3 * s, m - 1.5 * s, s * s, 0.95, 0.80)
    ll_ant = -np.inf
    for _ in range(iters):
        mu0, mu1, s2, p00, p11 = par
        _, filt, pred, ll = filtrar(y, par)
        T = len(y)
        sm = np.empty((T, 2))
        sm[-1] = filt[-1]
        t00 = t01 = t10 = t11 = 0.0
        a0, a1 = sm[-1]
        for t in range(T - 2, -1, -1):
            r0 = a0 / max(pred[t + 1, 0], 1e-300)
            r1 = a1 / max(pred[t + 1, 1], 1e-300)
            f0, f1 = filt[t]
            j00, j01 = f0 * p00 * r0, f0 * (1 - p00) * r1
            j10, j11 = f1 * (1 - p11) * r0, f1 * p11 * r1
            t00 += j00; t01 += j01; t10 += j10; t11 += j11
            a0, a1 = j00 + j01, j10 + j11                 # P(s_t = i | todo) = suma sobre s_t+1
            sm[t, 0], sm[t, 1] = a0, a1
        w0, w1 = sm[ok, 0], sm[ok, 1]
        mu0 = (w0 @ yo) / w0.sum()
        mu1 = (w1 @ yo) / w1.sum()
        s2 = max((w0 @ (yo - mu0) ** 2 + w1 @ (yo - mu1) ** 2) / len(yo), 1e-4)
        p00 = min(max(t00 / (t00 + t01), 0.5), 0.999)
        p11 = min(max(t11 / (t10 + t11), 0.3), 0.999)
        par = (mu0, mu1, s2, p00, p11)
        if abs(ll - ll_ant) < tol * max(1.0, abs(ll)):
            break
        ll_ant = ll
    if par[1] > par[0]:                                # régimen 1 siempre la recesión
        mu0, mu1, s2, p00, p11 = par
        par = (mu1, mu0, s2, p11, p00)
    return par


def componentes(ip, rs, u, c):
    cols = {}
    if c in ip and ip[c].notna().sum() > 60:
        cols["ip"] = 100 * np.log(ip[c] / ip[c].shift(3))
    if c in rs and rs[c].notna().sum() > 60:
        cols["rs"] = 100 * np.log(rs[c] / rs[c].shift(3))
    if c in u and u[c].notna().sum() > 60:
        cols["u"] = -(u[c] - u[c].shift(3))
    return pd.DataFrame(cols)


def compuesto(X, hasta):
    """Media de componentes estandarizados con la desviación típica de la muestra hasta 'hasta'."""
    sd = X[X.index <= hasta].std()
    return (X / sd).mean(axis=1, skipna=True).clip(-RECORTE, RECORTE)


def termometro(X, inicio=INICIO_OOS, min_meses=120):
    """Probabilidad filtrada fuera de muestra: reestimación cada enero, filtro durante el año."""
    X = X.loc[X.dropna(how="all").index.min():]
    out = pd.Series(np.nan, index=X.index)
    par = None
    for a in sorted({p.year for p in X.index if p >= inicio}):
        hasta = pd.Period(f"{a - 1}-12", "M")
        if X[X.index <= hasta].dropna(how="all").shape[0] < min_meses:
            continue
        y_est = compuesto(X, hasta)
        par = em_hamilton(y_est[y_est.index <= hasta].values, par)
        prob = filtrar(y_est.values, par)[0]
        sel = X.index.year == a
        out[sel] = prob[sel]
    return out


def termometro_hoy(X):
    """Estimación con todos los datos: lectura actual (filtrada) e historia (filtrada)."""
    X = X.loc[X.dropna(how="all").index.min():]
    hasta = X.dropna(how="all").index.max()
    y = compuesto(X, hasta)
    par = em_hamilton(y.values)
    prob = filtrar(y.values, par)[0]
    return pd.Series(prob, index=X.index), par, y


# ---------------------------------------------------------------------------
# Modelo 30 · Regla de Sahm
# ---------------------------------------------------------------------------
def sahm(u):
    u = u.interpolate(limit=1, limit_area="inside")   # huecos de 1 mes (p. ej. EE. UU. oct-2025, cierre del Gobierno)
    m3 = u.rolling(3).mean()
    return m3 - m3.shift(1).rolling(12).min()


# ---------------------------------------------------------------------------
# Evaluación común
# ---------------------------------------------------------------------------
def _tramos_bool(v, idx):
    out, i = [], 0
    while i < len(v):
        if v[i]:
            j = i
            while j + 1 < len(v) and v[j + 1]:
                j += 1
            out.append((idx[i], idx[j]))
            i = j + 1
        else:
            i += 1
    return out


def episodios(rec):
    r = rec.dropna()
    return _tramos_bool((r == 1).values, r.index)


def tramos(sig):
    s = sig.fillna(0).astype(bool)
    return _tramos_bool(s.values, s.index)


def evaluar(señal, rec, ultimo_mes_señal):
    """señal: 1/0/NaN por mes (ya con la regla de cada modelo)."""
    eps_all = episodios(rec)
    eps = [(s, f) for s, f in eps_all if s >= INICIO_EPI]
    det = []
    for s, f in eps:
        ventana = señal[(señal.index >= s - 6) & (señal.index <= s + ultimo_mes_señal)]
        if ventana.notna().sum() == 0:
            continue
        hit = ventana.fillna(0).astype(bool)
        det.append((s, f, bool(hit.any()), hit[hit].index.min() if hit.any() else None))
    trs = tramos(señal[señal.index >= INICIO_OOS])
    falsas = [t for t in trs if not any(t[1] >= s - 6 and t[0] <= f + 6 for s, f in eps_all)]
    return det, trs, falsas


def auc(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    rk = pd.Series(p).rank().values
    return (rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def veredicto(nombre, P, rec, señales, ultimo):
    ps, ys, D, T, F = [], [], [], [], []
    por_pais = {}
    for c in P:
        if c not in rec or c not in señales:
            continue
        r = rec[c]
        ind, sig = señales[c]
        sel = ind.index.intersection(r.index)
        sel = sel[sel >= INICIO_OOS]
        ps += list(ind.reindex(sel).values)
        ys += list(r.reindex(sel).values)
        det, trs, fal = evaluar(sig, r, ultimo)
        D += [(c,) + d for d in det]
        T += trs
        F += fal
        por_pais[c] = (sum(d[2] for d in det), len(det), len(trs), len(fal))
    a = auc(ps, ys)
    n_det = sum(d[3] for d in D)
    tasa_det = n_det / len(D) if D else np.nan
    tasa_fal = len(F) / len(T) if T else np.nan
    A, B, C = a >= 0.80, tasa_det >= 0.60, tasa_fal <= 1 / 3
    print(f"  AUC frente al estado actual: {a:.3f}  -> A {'OK' if A else 'NO'}")
    print(f"  Detección antes de que el PIB confirme: {n_det} de {len(D)} episodios ({tasa_det:.0%})"
          f"  -> B {'OK' if B else 'NO'}")
    print(f"  Falsas alarmas: {len(F)} de {len(T)} tramos de señal ({tasa_fal:.0%})  -> C {'OK' if C else 'NO'}")
    print("  Por país (detectados/episodios · tramos · falsos):")
    for c, (d, n, t, f) in por_pais.items():
        print(f"    {NOMBRES[c]:<12} {d}/{n}   {t} tramos   {f} falsos")
    paso = A and B and C
    print(f"  -> MODELO {nombre} {'APROBADO' if paso else 'NO PASA'}")
    return dict(auc=a, det=tasa_det, n_det=n_det, n_ep=len(D), fal=tasa_fal, n_fal=len(F), n_tr=len(T),
                paso=paso, por_pais=por_pais, D=D, F=F)


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def informe():
    pib, ip, rs, u = series(cargar_kei())
    rec = a_meses(recesion_trimestral(pib))

    print("\n=== Modelo 29 · Termómetro del ciclo (regímenes de Markov) ===")
    señ29, hist29, hoy29 = {}, {}, {}
    for c in P_MS:
        X = componentes(ip, rs, u, c)
        if X.shape[1] < 2:
            continue
        p_oos = termometro(X)
        sig = ((p_oos >= 0.5) & (p_oos.shift(1) >= 0.5)).astype(float)
        sig = sig.where(p_oos.notna() & p_oos.shift(1).notna())
        señ29[c] = (p_oos, sig)
        p_all, par, y = termometro_hoy(X)
        hist29[c] = p_all
        ult = y.dropna().index.max()
        hoy29[c] = (ult, float(p_all[ult]), par)
    r29 = veredicto("29", P_MS, rec, señ29, 4)

    print("\n=== Modelo 30 · Alarma de paro (regla de Sahm, 0,50 pp) ===")
    señ30, hoy30 = {}, {}
    for c in P_SAHM:
        if c not in u or u[c].notna().sum() < 60:
            continue
        s = sahm(u[c])
        señ30[c] = (s, (s >= UMBRAL_SAHM).astype(float).where(s.notna()))
        ult = s.dropna().index.max()
        hoy30[c] = (ult, float(s[ult]), float(u[c][ult]))
    r30 = veredicto("30", P_SAHM, rec, señ30, 5)

    curva = {}
    if os.path.exists(CSV_CURVA):
        cv = pd.read_csv(CSV_CURVA)
        curva = dict(zip(cv["pais"], cv["prob_recesion_12m"]))

    print("\n=== Monitor de hoy ===")
    print(f"  {'País':<12} {'Termómetro (29)':>20} {'Sahm (30)':>18} {'Curva 12m (28)':>15}")
    filas = []
    for c in PAISES:
        t, s, k = hoy29.get(c), hoy30.get(c), curva.get(c, np.nan)
        filas.append(dict(pais=c, mes_termometro=str(t[0]) if t else "", p_recesion_ahora=t[1] if t else np.nan,
                          mes_paro=str(s[0]) if s else "", sahm_pp=s[1] if s else np.nan, paro=s[2] if s else np.nan,
                          p_recesion_12m_curva=k))
        tt = f"{t[1]:6.0%} ({t[0]})" if t else "—"
        ss = f"{s[1]:+.2f} ({s[0]})" if s else "—"
        kk = f"{k:.0%}" if k == k else "—"
        print(f"  {NOMBRES[c]:<12} {tt:>20} {ss:>18} {kk:>15}")
    pd.DataFrame(filas).to_csv("ciclo_g10_hoy.csv", index=False)
    return dict(r29=r29, r30=r30, hist29=hist29, hoy29=hoy29, hoy30=hoy30, rec=rec, filas=filas)


# ---------------------------------------------------------------------------
# Panel (fondo negro)
# ---------------------------------------------------------------------------
def panel(S, ruta, mostrar):
    import matplotlib
    if not mostrar:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "black", "axes.facecolor": "black", "savefig.facecolor": "black",
                         "text.color": "white", "axes.labelcolor": "white", "xtick.color": "#bbbbbb",
                         "ytick.color": "#bbbbbb", "axes.edgecolor": "#444444", "font.size": 9})
    fig = plt.figure(figsize=(15.5, 9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.35, 1], hspace=0.42, wspace=0.28,
                          left=0.03, right=0.98, top=0.87, bottom=0.07)
    r29, r30 = S["r29"], S["r30"]
    fig.suptitle("AURUM · Modelos 29 y 30 · Monitor del ciclo G10: ¿estamos ya en recesión?", fontsize=15,
                 fontweight="bold", x=0.02, ha="left", y=0.975)
    fig.text(0.02, 0.925,
             f"29 Termómetro: AUC {r29['auc']:.2f}, detecta antes del PIB {r29['n_det']}/{r29['n_ep']}, falsas "
             f"{r29['n_fal']}/{r29['n_tr']} -> {'APROBADO' if r29['paso'] else 'NO PASA'}   ·   "
             f"30 Sahm: AUC {r30['auc']:.2f}, detecta {r30['n_det']}/{r30['n_ep']}, falsas {r30['n_fal']}/{r30['n_tr']}"
             f" -> {'APROBADO' if r30['paso'] else 'NO PASA'}", color="#cccccc", fontsize=10)

    def tit(ax, t):
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold", color="white")

    def color(v, amb, roj):
        return "#888888" if v != v else "#ff4d4d" if v >= roj else "#ffb000" if v >= amb else "#2ecc71"

    ax = fig.add_subplot(gs[:, 0])
    ax.axis("off")
    tit(ax, "Monitor de hoy")
    cab = ["País", "Recesión\nahora (29)", "Sahm pp\n(30)", "Recesión\n12m (28)"]
    xs = [0.0, 0.33, 0.62, 0.86]
    for x, h in zip(xs, cab):
        ax.text(x, 0.97, h, fontsize=9, fontweight="bold", color="#bbbbbb", va="top")
    for i, f in enumerate(S["filas"]):
        yv = 0.87 - i * 0.07
        ax.text(xs[0], yv, NOMBRES[f["pais"]], fontsize=10, va="center")
        p, s, k = f["p_recesion_ahora"], f["sahm_pp"], f["p_recesion_12m_curva"]
        ax.text(xs[1], yv, f"{p:.0%}" if p == p else "—", fontsize=11, color=color(p, .3, .5), va="center",
                fontweight="bold")
        ax.text(xs[1] + 0.12, yv, f["mes_termometro"] if p == p else "", fontsize=7, color="#888888", va="center")
        ax.text(xs[2], yv, f"{s:+.2f}" if s == s else "—", fontsize=11, color=color(s, .3, .5), va="center",
                fontweight="bold")
        ax.text(xs[2] + 0.12, yv, f["mes_paro"] if s == s else "", fontsize=7, color="#888888", va="center")
        ax.text(xs[3], yv, f"{k:.0%}" if k == k else "—", fontsize=11, color=color(k, .3, .5), va="center")
    ax.text(0, 0.0, "Verde: tranquilo · ámbar: vigilar · rojo: señal.\nSahm: rojo desde +0,50 pp (umbral fijo).\n"
            "Recesión 12m (28, curva) no pasó su validación:\nsolo como contexto. Fecha = último dato.",
            fontsize=8, color="#999999", va="bottom")

    paises_h = [c for c in ["USA", "DEU", "GBR", "JPN"] if c in S["hist29"]]
    sub = gs[0, 1:].subgridspec(2, 2, hspace=0.55, wspace=0.15)
    for k, c in enumerate(paises_h):
        ax = fig.add_subplot(sub[k // 2, k % 2])
        p = S["hist29"][c]
        p = p[p.index >= pd.Period("1990-01", "M")]
        x = p.index.to_timestamp()
        r = S["rec"][c].reindex(p.index).fillna(0).values == 1
        for a, b in _tramos_bool(r, np.arange(len(r))):
            ax.axvspan(x[a], x[b] + pd.Timedelta(days=30), color="#5a2a2a", lw=0)
        ax.plot(x, p.values * 100, color="#ffb000", lw=0.9)
        ax.axhline(50, color="#666666", lw=0.6, ls="--")
        ax.set_ylim(0, 100)
        ax.tick_params(labelsize=7.5)
        ax.set_title(f"{NOMBRES[c]} · P(recesión ahora) · hoy {S['hoy29'][c][1]:.0%}", loc="left", fontsize=9,
                     color="white", fontweight="bold")
        ax.grid(color="#222222", lw=0.5)
    fig.text(0.37, 0.475, "Franjas = recesiones del PIB (2 trimestres negativos). Línea = probabilidad filtrada "
             "(datos hasta cada mes; parámetros con toda la muestra).", fontsize=7.5, color="#888888")

    ax = fig.add_subplot(gs[1, 1])
    tit(ax, "Detección antes de la confirmación del PIB")
    paises = [c for c in PAISES if c in r29["por_pais"] or c in r30["por_pais"]]
    yy = np.arange(len(paises))
    d29 = [r29["por_pais"].get(c, (0, 0, 0, 0)) for c in paises]
    d30 = [r30["por_pais"].get(c, (0, 0, 0, 0)) for c in paises]
    ax.barh(yy + 0.2, [d[0] for d in d29], 0.4, color="#ffb000", label="29 termómetro")
    ax.barh(yy - 0.2, [d[0] for d in d30], 0.4, color="#00bfff", label="30 Sahm")
    for i, (a, b) in enumerate(zip(d29, d30)):
        n = max(a[1], b[1])
        ax.text(n + 0.1, i, f"de {n}", fontsize=7.5, va="center", color="#bbbbbb")
    ax.set_yticks(yy)
    ax.set_yticklabels([NOMBRES[c] for c in paises])
    ax.set_xlim(0, max(max(a[1], b[1]) for a, b in zip(d29, d30)) + 1.6)
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="lower right")
    ax.grid(color="#222222", lw=0.5)
    ax.set_xlabel("episodios de recesión detectados desde 1996")

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    txt = ("Cómo usarlo\n"
           "• Termómetro (29): probabilidad de que el país\n  ya esté en recesión según producción, ventas\n"
           "  y paro. Por encima del 50 % dos meses = señal.\n"
           "• Sahm (30): subida del paro (media 3 meses)\n  sobre su mínimo del último año. +0,50 = señal.\n"
           "• Los dos llegan ANTES que el PIB, que necesita\n  dos trimestres negativos y se publica tarde.\n"
           "• Para mercado: señal en EE. UU. o Europa =\n  bonos al alza, bancos centrales que recortan,\n"
           "  divisas cíclicas (AUD, NZD, NOK) presionadas.")
    ax.text(0, 1, txt, va="top", fontsize=9.3, color="#dddddd", linespacing=1.45)
    fig.text(0.02, 0.01, "Fuente: OCDE (KEI). Fuera de muestra desde 1995, reestimación cada enero. "
             "Contenido educativo, no es asesoramiento.", fontsize=7.5, color="#888888")
    fig.savefig(ruta, dpi=130)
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
        print(f"  [{'OK' if cond else 'FALLO'}] {nombre} {extra}")

    print("Pruebas de los modelos 29 y 30")
    rng = np.random.default_rng(3)
    T, st = 3000, np.zeros(3000, int)
    for t in range(1, T):
        st[t] = st[t - 1] if rng.random() < (0.97 if st[t - 1] == 0 else 0.85) else 1 - st[t - 1]
    y = np.where(st == 0, 0.5, -1.5) + rng.normal(0, 0.7, T)
    par = em_hamilton(y)
    check("EM recupera medias (0,5; -1,5)", abs(par[0] - 0.5) < 0.1 and abs(par[1] + 1.5) < 0.15, f"{np.round(par, 3)}")
    check("EM recupera persistencias (0,97; 0,85)", abs(par[3] - 0.97) < 0.02 and abs(par[4] - 0.85) < 0.05)
    pf = filtrar(y, par)[0]
    acierto = ((pf > 0.5) == (st == 1)).mean()
    check("filtro clasifica bien (> 90 %)", acierto > 0.9, f"({acierto:.1%})")
    y2 = y.copy()
    y2[2000:] = -5
    check("filtro sin mirar el futuro", np.allclose(pf[:2000], filtrar(y2, par)[0][:2000]))
    yn = y.copy()
    yn[100] = np.nan
    check("NaN no rompe el filtro", np.isfinite(filtrar(yn, par)[0]).all())
    par_inv = em_hamilton(-y)
    check("régimen 1 = media más baja", par_inv[1] < par_inv[0])
    idx = pd.period_range("2000-01", periods=30, freq="M")
    u = pd.Series([4.0] * 15 + [4.2, 4.5, 4.8, 5.0, 5.2] + [5.2] * 10, index=idx)
    s = sahm(u)
    check("Sahm 0 con paro plano", abs(s.iloc[14]) < 1e-12)
    check("Sahm = media3 - mínimo previo", abs(s.iloc[17] - ((4.2 + 4.5 + 4.8) / 3 - 4.0)) < 1e-12, f"({s.iloc[17]:.3f})")
    m = pd.period_range("1995-01", periods=120, freq="M")
    rec = pd.Series(0.0, index=m)
    rec[(m >= pd.Period("2001-04", "M")) & (m <= pd.Period("2001-12", "M"))] = 1
    sig = pd.Series(0.0, index=m)
    sig[(m >= pd.Period("2001-06", "M")) & (m <= pd.Period("2001-11", "M"))] = 1
    sig[(m >= pd.Period("1998-01", "M")) & (m <= pd.Period("1998-02", "M"))] = 1
    det, trs, fal = evaluar(sig, rec, 4)
    check("detección en ventana", len(det) == 1 and det[0][2] and det[0][3] == pd.Period("2001-06", "M"))
    check("falsa alarma contada", len(trs) == 2 and len(fal) == 1)
    sig2 = pd.Series(0.0, index=m)
    sig2[m >= pd.Period("2001-10", "M")] = 1
    check("señal tardía no cuenta", not evaluar(sig2, rec, 4)[0][0][2])
    print("TODAS LAS PRUEBAS OK" if ok else "HAY FALLOS")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--sin-ventana", action="store_true")
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if a.test:
        sys.exit(0 if pruebas() else 1)
    S = informe()
    panel(S, "ciclo_g10.png", mostrar=not a.sin_ventana)
    print("\nPanel guardado: ciclo_g10.png")


if __name__ == "__main__":
    main()
