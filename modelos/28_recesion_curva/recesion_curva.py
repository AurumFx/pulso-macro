"""
AURUM · Modelo 28 · Probabilidad de recesión en el G10 a partir de la curva
==========================================================================
 - Estrella y Mishkin (1998), "Predicting U.S. recessions: financial variables
   as leading indicators", Review of Economics and Statistics 80(1): la
   pendiente 10 años - 3 meses es el mejor anticipador de recesiones.
 - Engstrom y Sharpe (2019), "The near-term forward yield spread as a leading
   indicator", Financial Analysts Journal 75(4): el spread de forwards cercanos
   (forward a 3 meses dentro de 6 trimestres menos el tipo a 3 meses) recoge
   lo que el mercado espera del banco central y anticipa mejor.

Para qué sirve
--------------
Da cada mes, para 12 países, la probabilidad de que la economía entre o siga
en recesión en algún momento de los próximos 12 meses. Es el semáforo lento del
monitor: avisa con meses de antelación, aunque no dice cuándo exactamente.

Datos
-----
 - OCDE (KEI): PIB real trimestral (variación trimestral), bono a 10 años
   (IRLT) y tipo a 3 meses (IR3TIB; si falta, el tipo a la vista IRSTCI), en
   medias mensuales.
 - Fed (Gürkaynak, Sack y Wright): curva cupón cero diaria de EE. UU.
 - Recesión (todos los países, la misma regla): un trimestre está en recesión
   si su PIB cae y también cae el trimestre anterior o el siguiente (la regla
   de los "dos trimestres negativos"). En EE. UU. también se usan las fechas
   oficiales del NBER (parte 2).

REGLAS DE APROBADO (fijadas ANTES de ver ningún resultado)
---------------------------------------------------------
Objetivo del mes t: 1 si algún mes entre t+1 y t+12 está en recesión.
Señal del mes t: pendiente 10a - 3m del mes t (se conoce al cierre del mes).
Modelo: probit de panel con coeficientes comunes a los 12 países,
P = Φ(a + b·pendiente), reestimado cada mes con ventana creciente.
Para no mirar el futuro, al predecir en t solo se usan pares (señal, objetivo)
con s <= t-18 (los 12 meses del objetivo más ~6 meses hasta que el PIB confirma
la recesión). Predicciones fuera de muestra desde 1995-01.
Referencia ("climatología"): la frecuencia histórica de recesión del panel en
la misma muestra de estimación.

Parte 1 · Panel G10
 A. Brier skill score del panel > 0 (el modelo acierta más que la frecuencia
    histórica) con prueba de Diebold-Mariano (Newey-West, 12 retardos)
    p < 0,05.
 B. AUC del panel >= 0,70.
 C. Brier skill score > 0 en al menos 7 de los 12 países.
 D. Brier skill score del panel > 0 en 1995-2010 y en 2011-hoy.
 La parte 1 pasa si cumple A, B, C y D.
 Secundario (solo se informa): añadir la variación a 12 meses del tipo corto
 (endurecimiento monetario) y ver si mejora con Diebold-Mariano p < 0,05.

Parte 2 · EE. UU. con fechas del NBER (curva de la Fed, fin de mes)
 Probit univariante; entrenamiento con s <= t-24 (el NBER tarda hasta un año
 en fechar); fuera de muestra desde 1985-01.
 A2. El spread de forwards cercanos tiene Brier skill score > 0 con
     Diebold-Mariano p < 0,05.
 B2. Su Brier es menor que el de la pendiente 10a - 3m (comparación puntual).
 La parte 2 pasa si cumple A2 y B2.

Uso:
    python3 recesion_curva.py                # informe + panel (recesion_curva.png)
    python3 recesion_curva.py --test
    python3 recesion_curva.py --sin-ventana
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
URL_KEI = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_KEI@DF_KEI,4.0/"
           + "+".join(PAISES) + "......?startPeriod=1955-01&format=csvfile")
URL_GSW = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
MEDIDAS = ["B1GQ_Q", "IRLT", "IR3TIB", "IRSTCI", "UNEMP", "PRVM", "TOVM"]
INICIO_OOS = pd.Period("1995-01", "M")
MITAD = pd.Period("2011-01", "M")
INICIO_OOS_US = pd.Period("1985-01", "M")
RETRASO = 18          # s <= t-18 en el panel
RETRASO_US = 24       # s <= t-24 con fechas del NBER
H = 12

# Fechas del NBER (pico, valle). Meses de recesión: del mes siguiente al pico hasta el valle.
# Si el NBER fecha una recesión nueva, se añade aquí.
NBER = [("1957-08", "1958-04"), ("1960-04", "1961-02"), ("1969-12", "1970-11"), ("1973-11", "1975-03"),
        ("1980-01", "1980-07"), ("1981-07", "1982-11"), ("1990-07", "1991-03"), ("2001-03", "2001-11"),
        ("2007-12", "2009-06"), ("2020-02", "2020-04")]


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


def _bajar(url, timeout=300):
    for intento in range(3):                         # la OCDE limita las peticiones: se reintenta
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)"})
            with urllib.request.urlopen(req, timeout=timeout, context=_ssl()) as r:
                return r.read()
        except Exception:
            if intento == 2:
                raise
            time.sleep(30)


def cargar_kei():
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, "kei_g10.csv")
    if not (os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400):
        d = pd.read_csv(io.BytesIO(_bajar(URL_KEI)))
        d = d[d["MEASURE"].isin(MEDIDAS)]
        d.to_csv(f, index=False)
    return pd.read_csv(f)


def series_kei(d):
    """PIB trimestral (variación t/t, %), tipo largo y corto mensuales (decimal)."""
    q = d[(d["MEASURE"] == "B1GQ_Q") & (d["FREQ"] == "Q") & (d["TRANSFORMATION"] == "G1")].copy()
    q["p"] = pd.PeriodIndex(q["TIME_PERIOD"].str.replace("-Q", "Q"), freq="Q")
    pib = q.pivot_table(index="p", columns="REF_AREA", values="OBS_VALUE").reindex(columns=PAISES)
    m = d[(d["FREQ"] == "M") & d["MEASURE"].isin(["IRLT", "IR3TIB", "IRSTCI"])].copy()
    m["p"] = pd.PeriodIndex(m["TIME_PERIOD"], freq="M")
    piv = m.pivot_table(index="p", columns=["MEASURE", "REF_AREA"], values="OBS_VALUE")
    largo = piv["IRLT"].reindex(columns=PAISES) / 100
    corto = piv["IR3TIB"].reindex(columns=PAISES).combine_first(piv["IRSTCI"].reindex(columns=PAISES)) / 100
    return pib, largo, corto


def cargar_gsw():
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, "feds200628.csv")
    if not (os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400):
        open(f, "wb").write(_bajar(URL_GSW, 180))
    lineas = open(f, encoding="utf-8", errors="ignore").read().splitlines()
    i = next(k for k, l in enumerate(lineas) if l.startswith("Date"))
    g = pd.read_csv(io.StringIO("\n".join(lineas[i:])), na_values=["NA", ""])
    g["Date"] = pd.to_datetime(g["Date"])
    return g.set_index("Date").sort_index()


def svensson(par, años):
    """Rendimiento cupón cero (compuesto continuo, %) con los parámetros GSW."""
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
    return b0[:, None] + b1[:, None] * f1 + b2[:, None] * f2 + np.nan_to_num(b3)[:, None] * f3


def spreads_eeuu(gsw):
    """Fin de mes: pendiente 10a-3m y spread de forwards cercanos (Engstrom-Sharpe), en puntos %."""
    m = gsw.groupby(gsw.index.to_period("M")).last()
    m = m[m["BETA0"].notna()]
    y = svensson(m, np.array([0.25, 1.5, 1.75, 10.0]))
    y3, y18, y21, y10 = y.T
    fwd = (y21 * 1.75 - y18 * 1.5) / 0.25                 # forward a 3 meses dentro de 6 trimestres
    out = pd.DataFrame({"pend": y10 - y3, "es": fwd - y3}, index=m.index)
    if "SVENY10" in m:                                    # sin bono a 10 años en el ajuste, no hay pendiente
        out.loc[m["SVENY10"].isna().values, "pend"] = np.nan
    return out


# ---------------------------------------------------------------------------
# Recesiones y objetivo
# ---------------------------------------------------------------------------
def recesion_trimestral(g):
    """1 si el PIB cae este trimestre y también el anterior o el siguiente; NaN si no se puede saber."""
    neg = (g < 0).astype(float).where(g.notna())
    ant, sig = neg.shift(1), neg.shift(-1)
    rec = ((neg == 1) & ((ant == 1) | (sig == 1))).astype(float)
    desconocido = neg.isna() | ((neg == 1) & (ant != 1) & sig.isna())
    return rec.mask(desconocido)


def a_meses(rq):
    idx = pd.period_range(rq.index[0].asfreq("M", "s"), rq.index[-1].asfreq("M", "e"), freq="M")
    trim = idx.asfreq("Q")
    return pd.DataFrame(rq.reindex(trim).values, index=idx, columns=rq.columns)


def recesion_nber(idx):
    r = pd.Series(0.0, index=idx)
    for p, v in NBER:
        r[(idx > pd.Period(p, "M")) & (idx <= pd.Period(v, "M"))] = 1.0
    return r


def objetivo(rec_m, h=H):
    """1 si algún mes de t+1..t+h está en recesión; NaN si alguno es desconocido."""
    es_serie = isinstance(rec_m, pd.Series)
    r = rec_m.to_frame() if es_serie else rec_m
    fut = [r.shift(-k) for k in range(1, h + 1)]
    arr = np.stack([f.values for f in fut])                # (h, T, N)
    falta = np.isnan(arr).any(axis=0)
    with np.errstate(invalid="ignore"):
        mx = np.where(falta, np.nan, np.nan_to_num(arr).max(axis=0))
    out = pd.DataFrame(mx, index=r.index, columns=r.columns)
    return out.iloc[:, 0] if es_serie else out


# ---------------------------------------------------------------------------
# Probit (sin scipy)
# ---------------------------------------------------------------------------
def Phi(x):
    """Normal acumulada (Abramowitz-Stegun 7.1.26, error < 1,5e-7)."""
    x = np.asarray(x, float)
    z = np.abs(x) / sqrt(2)
    t = 1 / (1 + 0.3275911 * z)
    e = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-z * z)
    return 0.5 * (1 + np.sign(x) * e)


def phi(x):
    return np.exp(-0.5 * np.asarray(x, float) ** 2) / sqrt(2 * np.pi)


def probit(X, y, iters=60):
    """Máxima verosimilitud por Newton (puntuación de Fisher). X ya lleva la constante."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        xb = X @ b
        P = np.clip(Phi(xb), 1e-10, 1 - 1e-10)
        f = phi(xb)
        g = X.T @ (f * (y - P) / (P * (1 - P)))
        w = f ** 2 / (P * (1 - P))
        Hs = (X * w[:, None]).T @ X
        paso = np.linalg.solve(Hs + 1e-9 * np.eye(len(b)), g)
        b = b + paso
        if np.max(np.abs(paso)) < 1e-8:
            break
    return b


def largo_panel(señales, y):
    """Apila (mes, país, señales..., objetivo)."""
    partes = []
    for c in y.columns:
        df = pd.DataFrame({k: v[c] for k, v in señales.items()})
        df["y"] = y[c]
        df["pais"] = c
        df["mes"] = df.index
        partes.append(df)
    return pd.concat(partes, ignore_index=True)


def oos_probit(L, cols, inicio, retraso, min_obs=120, min_pos=10):
    """Predicción fuera de muestra mes a mes. Devuelve DataFrame (mes, pais, p_mod, p_clim, y)."""
    L = L.dropna(subset=cols).copy()
    meses = sorted(m for m in L["mes"].unique() if m >= inicio)
    res = []
    for t in meses:
        tr = L[(L["mes"] <= t - retraso) & L["y"].notna()]
        if len(tr) < min_obs or tr["y"].sum() < min_pos:
            continue
        X = np.column_stack([np.ones(len(tr))] + [tr[c].values for c in cols])
        b = probit(X, tr["y"].values)
        hoy = L[L["mes"] == t]
        Xh = np.column_stack([np.ones(len(hoy))] + [hoy[c].values for c in cols])
        res.append(pd.DataFrame({"mes": t, "pais": hoy["pais"].values, "p_mod": Phi(Xh @ b),
                                 "p_clim": tr["y"].mean(), "y": hoy["y"].values}))
    return pd.concat(res, ignore_index=True) if res else pd.DataFrame()


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def nw_t(x, lags=12):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return np.nan
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / sqrt(v / n) if v > 0 else np.nan


def p_una_cola(t):
    return 1 - 0.5 * (1 + erf(t / sqrt(2))) if np.isfinite(t) else np.nan


def bss(R, col="p_mod", ref="p_clim"):
    R = R.dropna(subset=["y"])
    bm, br = ((R[col] - R["y"]) ** 2).mean(), ((R[ref] - R["y"]) ** 2).mean()
    return 1 - bm / br, bm, br


def dm(R, col="p_mod", ref="p_clim"):
    """Diebold-Mariano sobre la media mensual del panel de (Brier ref - Brier modelo)."""
    R = R.dropna(subset=["y"]).copy()
    R["d"] = (R[ref] - R["y"]) ** 2 - (R[col] - R["y"]) ** 2
    serie = R.groupby("mes")["d"].mean().sort_index()
    t = nw_t(serie.values, 12)
    return t, p_una_cola(t)


def auc(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    rk = pd.Series(p).rank().values
    return (rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def preparar():
    d = cargar_kei()
    pib, largo, corto = series_kei(d)
    rec_m = a_meses(recesion_trimestral(pib))
    idx = largo.index.union(rec_m.index)
    rec_m = rec_m.reindex(idx)
    y = objetivo(rec_m)
    pend = (largo - corto).reindex(idx) * 100
    dcorto = (corto - corto.shift(12)).reindex(idx) * 100
    return dict(pib=pib, rec_m=rec_m, y=y, pend=pend, dcorto=dcorto)


def informe():
    S = preparar()
    L = largo_panel({"pend": S["pend"], "dcorto": S["dcorto"]}, S["y"])
    print("\n=== Parte 1 · Panel G10: pendiente 10a-3m -> recesión en los próximos 12 meses ===")
    R = oos_probit(L, ["pend"], INICIO_OOS, RETRASO)
    R2 = oos_probit(L, ["pend", "dcorto"], INICIO_OOS, RETRASO)
    Re = R.dropna(subset=["y"])
    b_all, bm, br = bss(Re)
    t_dm, p_dm = dm(Re)
    a_all = auc(Re["p_mod"], Re["y"])
    print(f"  Observaciones fuera de muestra: {len(Re)} (meses x país), recesión en el {Re['y'].mean():.0%}")
    print(f"  Brier modelo {bm:.4f} vs climatología {br:.4f} -> skill {b_all:+.1%}  (DM t {t_dm:.2f}, p {p_dm:.4f})")
    print(f"  AUC {a_all:.3f}")
    filas, n_pos = [], 0
    for c in PAISES:
        rc = Re[Re["pais"] == c]
        if len(rc) < 24 or rc["y"].nunique() < 2:
            filas.append((c, np.nan, np.nan, len(rc)))
            continue
        b, _, _ = bss(rc)
        filas.append((c, b, auc(rc["p_mod"], rc["y"]), len(rc)))
        n_pos += b > 0
    print("  Por país (skill de Brier · AUC · meses):")
    for c, b, a, n in filas:
        print(f"    {NOMBRES[c]:<12} {b:+7.1%}   {a:5.3f}   {n}" if np.isfinite(b)
              else f"    {NOMBRES[c]:<12}  sin recesiones suficientes ({n} meses)")
    n_val = sum(np.isfinite(b) for _, b, _, _ in filas)
    h1 = bss(Re[Re["mes"] < MITAD])[0]
    h2 = bss(Re[Re["mes"] >= MITAD])[0]
    print(f"  Mitades: 1995-2010 {h1:+.1%} · 2011-hoy {h2:+.1%}")
    A = b_all > 0 and p_dm < 0.05
    B = a_all >= 0.70
    C = n_pos >= 7
    D = h1 > 0 and h2 > 0
    print(f"  A {'OK' if A else 'NO'} · B {'OK' if B else 'NO'} · C {'OK' if C else 'NO'} ({n_pos} de {n_val} con datos)"
          f" · D {'OK' if D else 'NO'}")
    parte1 = A and B and C and D
    print(f"  -> PARTE 1 {'APROBADA' if parte1 else 'NO PASA'}")
    R2e = R2.dropna(subset=["y"]).merge(Re[["mes", "pais", "p_mod"]], on=["mes", "pais"], suffixes=("", "_base"))
    t2, p2 = dm(R2e, "p_mod", "p_mod_base")
    print(f"  Secundario: + endurecimiento (Δ12m tipo corto): skill {bss(R2e)[0]:+.1%}; "
          f"mejora sobre la pendiente sola: DM t {t2:.2f}, p {p2:.3f}")

    print("\n=== Parte 2 · EE. UU. con fechas del NBER ===")
    U = spreads_eeuu(cargar_gsw())
    recU = recesion_nber(U.index)
    yU = objetivo(recU)
    LU = pd.DataFrame({"pend": U["pend"], "es": U["es"], "y": yU, "pais": "USA", "mes": U.index})
    LUb = LU.dropna(subset=["pend", "es"])
    RP = oos_probit(LUb, ["pend"], INICIO_OOS_US, RETRASO_US, min_obs=120, min_pos=6)
    RE = oos_probit(LUb, ["es"], INICIO_OOS_US, RETRASO_US, min_obs=120, min_pos=6)
    M = RE.dropna(subset=["y"]).merge(RP[["mes", "p_mod"]], on="mes", suffixes=("", "_pend"))
    bE = bss(M)[0]
    bP = bss(M, "p_mod_pend")[0]
    tE, pE = dm(M)
    tEP, pEP = dm(M, "p_mod", "p_mod_pend")
    print(f"  Meses fuera de muestra: {len(M)} ({M['y'].mean():.0%} con recesión en los 12 meses siguientes)")
    print(f"  Forwards cercanos: skill {bE:+.1%} (DM t {tE:.2f}, p {pE:.4f}) · AUC {auc(M['p_mod'], M['y']):.3f}")
    print(f"  Pendiente 10a-3m:  skill {bP:+.1%} · AUC {auc(M['p_mod_pend'], M['y']):.3f}")
    print(f"  Forwards cercanos frente a pendiente: DM t {tEP:.2f}, p {pEP:.3f}")
    A2 = bE > 0 and pE < 0.05
    B2 = bE > bP
    parte2 = A2 and B2
    print(f"  A2 {'OK' if A2 else 'NO'} · B2 {'OK' if B2 else 'NO'} -> PARTE 2 {'APROBADA' if parte2 else 'NO PASA'}")

    # Lectura de hoy: modelo estimado con todo lo disponible (mismo retraso)
    print("\n=== Hoy ===")
    ult = L.dropna(subset=["pend"]).groupby("pais")["mes"].max()
    t_hoy = ult.max()
    tr = L[(L["mes"] <= t_hoy - RETRASO) & L["y"].notna()].dropna(subset=["pend"])
    b = probit(np.column_stack([np.ones(len(tr)), tr["pend"].values]), tr["y"].values)
    hoy = []
    for c in PAISES:
        if c not in ult:
            continue
        m = ult[c]
        s = S["pend"].loc[m, c]
        hoy.append((c, m, s, float(Phi(b[0] + b[1] * s))))
    hoy.sort(key=lambda r: -r[3])
    print(f"  Probit del panel: P = Φ({b[0]:.3f} {b[1]:+.3f} x pendiente)   [climatología {tr['y'].mean():.0%}]")
    for c, m, s, p in hoy:
        print(f"    {NOMBRES[c]:<12} {str(m)}  pendiente {s:+5.2f} pp  ->  P(recesión 12m) {p:5.1%}")
    trU = LU[(LU["mes"] <= LU["mes"].max() - RETRASO_US) & LU["y"].notna()].dropna(subset=["es"])
    bU = probit(np.column_stack([np.ones(len(trU)), trU["es"].values]), trU["y"].values)
    Ues = U.dropna(subset=["es"])
    pU = float(Phi(bU[0] + bU[1] * Ues["es"].iloc[-1]))
    print(f"  EE. UU. (NBER) con forwards cercanos, {Ues.index[-1]}: spread {Ues['es'].iloc[-1]:+.2f} pp -> P {pU:.1%}")

    pd.DataFrame(hoy, columns=["pais", "mes", "pendiente_pp", "prob_recesion_12m"]).to_csv("recesion_curva_hoy.csv", index=False)
    return dict(R=Re, filas=filas, hoy=hoy, b=b, bU=bU, U=U, recU=recU, M=M, pU=pU,
                res=dict(skill=b_all, p=p_dm, auc=a_all, n_pos=n_pos, n_val=n_val, h1=h1, h2=h2,
                         parte1=parte1, parte2=parte2, bE=bE, bP=bP, pE=pE, p2=p2))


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
    fig = plt.figure(figsize=(15, 8.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.4, 1], hspace=0.38, wspace=0.3,
                          left=0.08, right=0.98, top=0.88, bottom=0.08)
    r = S["res"]
    fig.suptitle("AURUM · Modelo 28 · Probabilidad de recesión en el G10 por la curva", fontsize=15,
                 fontweight="bold", x=0.02, ha="left", y=0.975)
    fig.text(0.02, 0.925, f"Panel G10 fuera de muestra desde 1995: mejora del Brier {r['skill']:+.0%} frente a la "
             f"frecuencia histórica (p {r['p']:.3f}), AUC {r['auc']:.2f} · Parte 1 {'APROBADA' if r['parte1'] else 'NO PASA'}"
             f" · EE. UU. con forwards cercanos {'APROBADA' if r['parte2'] else 'NO PASA'}", color="#cccccc", fontsize=10)

    def tit(ax, t):
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold", color="white")
        ax.grid(color="#222222", lw=0.6)

    ax = fig.add_subplot(gs[:, 0])
    hoy = S["hoy"][::-1]
    cols = ["#ff4d4d" if p >= 0.5 else "#ffb000" if p >= 0.3 else "#2ecc71" for *_, p in hoy]
    ax.barh([NOMBRES[c] for c, *_ in hoy], [p * 100 for *_, p in hoy], color=cols)
    for i, (c, m, s, p) in enumerate(hoy):
        ax.text(p * 100 + 1, i, f"{p:.0%}  ({s:+.2f} pp)", va="center", fontsize=8.5, color="white")
    ax.set_xlim(0, 100)
    ax.set_xlabel("% probabilidad de recesión en 12 meses")
    tit(ax, "Hoy · P(recesión) y pendiente 10a-3m")

    ax = fig.add_subplot(gs[0, 1])
    U, rec = S["U"], S["recU"]
    x = U.index.to_timestamp()
    pU = Phi(S["bU"][0] + S["bU"][1] * U["es"].values)
    en = rec.values == 1
    ini = np.where(en & ~np.r_[False, en[:-1]])[0]
    fin = np.where(en & ~np.r_[en[1:], False])[0]
    for a, b in zip(ini, fin):
        ax.axvspan(x[a], x[b] + pd.Timedelta(days=30), color="#5a2a2a", lw=0)
    ax.plot(x, pU * 100, color="#ffb000", lw=1.1, label="P(recesión 12m) · forwards cercanos")
    ax.set_ylim(0, 100)
    ax.set_xlim(pd.Timestamp("1972-01-01"), x[-1])
    ax2 = ax.twinx()
    ax2.plot(x, U["es"], color="#00bfff", lw=0.6, alpha=0.7, label="spread de forwards cercanos (pp, dcha.)")
    ax2.axhline(0, color="#00bfff", lw=0.5, ls=":")
    ax2.set_ylim(-5, 5)
    ax2.tick_params(colors="#00bfff")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, facecolor="black", edgecolor="#444444")
    tit(ax, f"EE. UU. · franjas = recesiones NBER · hoy {S['pU']:.0%}")

    ax = fig.add_subplot(gs[1, 1])
    filas = sorted([f for f in S["filas"] if np.isfinite(f[1])], key=lambda f: f[1])
    ax.barh([NOMBRES[c] for c, *_ in filas], [b * 100 for _, b, _, _ in filas],
            color=["#2ecc71" if b > 0 else "#ff4d4d" for _, b, _, _ in filas])
    ax.axvline(0, color="#888888", lw=0.8)
    ax.set_xlabel("% de mejora del Brier frente a la frecuencia histórica (fuera de muestra)")
    tit(ax, f"Por país · {r['n_pos']} de {r['n_val']} mejoran · mitades {r['h1']:+.0%} / {r['h2']:+.0%}")

    ax = fig.add_subplot(gs[0, 2])
    R = S["R"]
    cortes = np.array([0, .1, .2, .3, .5, .7, 1.0])
    g = R.groupby(pd.cut(R["p_mod"], cortes, include_lowest=True), observed=True).agg(
        p=("p_mod", "mean"), y=("y", "mean"), n=("y", "size"))
    ax.plot([0, 100], [0, 100], color="#666666", lw=0.8, ls="--")
    ax.scatter(g["p"] * 100, g["y"] * 100, s=np.sqrt(g["n"]) * 6, color="#00bfff")
    for _, f in g.iterrows():
        ax.text(f["p"] * 100 + 2, f["y"] * 100, f"n={int(f['n'])}", fontsize=7, color="#bbbbbb")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("probabilidad estimada (%)")
    ax.set_ylabel("frecuencia real (%)")
    tit(ax, "Calibración (panel, fuera de muestra)")

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    altos = [NOMBRES[c] for c, _, _, p in S["hoy"] if p >= 0.3]
    txt = ("Cómo leerlo\n"
           "• Curva invertida (pendiente < 0) = el mercado\n  espera bajadas de tipos: la probabilidad sube.\n"
           "• Es un aviso LENTO: anticipa la recesión con\n  meses de margen, no el mes exacto.\n"
           "• Por encima del 30 %: mirar paro y producción\n  (modelos 29 y 30) para confirmar.\n\n"
           f"Hoy por encima del 30 %: {', '.join(altos) if altos else 'ninguno'}\n\n"
           f"Probit del panel: Φ({S['b'][0]:.2f} {S['b'][1]:+.2f} × pendiente)")
    ax.text(0, 1, txt, va="top", fontsize=9.5, color="#dddddd", linespacing=1.5)
    fig.text(0.02, 0.01, "Fuentes: OCDE (KEI), Reserva Federal (curva GSW), NBER. Recesión = 2 trimestres de PIB negativo. "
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

    print("Pruebas del modelo 28")
    xs = np.array([-3, -1, 0, 0.5, 2.5])
    ref = np.array([0.0013499, 0.1586553, 0.5, 0.6914625, 0.9937903])
    check("Φ con error < 1e-6", np.max(np.abs(Phi(xs) - ref)) < 1e-6)
    rng = np.random.default_rng(1)
    x = rng.normal(size=20000)
    y = (0.3 - 1.2 * x + rng.normal(size=20000) > 0).astype(float)
    b = probit(np.column_stack([np.ones_like(x), x]), y)
    check("probit recupera (0,3; -1,2)", abs(b[0] - 0.3) < 0.05 and abs(b[1] + 1.2) < 0.05, f"{b.round(3)}")
    q = pd.period_range("2000Q1", periods=8, freq="Q")
    g = pd.DataFrame({"A": [1, -1, 1, -1, -1, 1, 1, -1]}, index=q)
    rq = recesion_trimestral(g)["A"].tolist()
    check("regla de 2 trimestres", rq[:7] == [0, 0, 0, 1, 1, 0, 0] and np.isnan(rq[7]), f"{rq}")
    rm = a_meses(recesion_trimestral(g))
    check("trimestre -> 3 meses", rm.loc[pd.Period("2000-10", "M"), "A"] == 1 and rm.loc[pd.Period("2000-09", "M"), "A"] == 0)
    m = pd.period_range("2000-01", periods=50, freq="M")
    r = pd.Series(0.0, index=m)
    r.iloc[20] = 1
    yv = objetivo(r)
    check("objetivo mira t+1..t+12", yv.iloc[8] == 1 and yv.iloc[7] == 0 and yv.iloc[19] == 1 and yv.iloc[20] == 0,
          f"{yv.iloc[6:10].tolist()}")
    check("objetivo NaN al final", np.isnan(yv.iloc[-1]) and yv.iloc[-13] == 0)
    check("AUC perfecta = 1", auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0)
    check("AUC aleatoria ~ 0,5", abs(auc(rng.random(5000), rng.integers(0, 2, 5000)) - 0.5) < 0.03)
    meses = pd.period_range("1960-01", periods=600, freq="M")
    yy = pd.DataFrame({"A": (rng.random(600) < 0.2).astype(float), "B": (rng.random(600) < 0.2).astype(float)}, index=meses)
    ss = pd.DataFrame(rng.normal(size=(600, 2)), index=meses, columns=["A", "B"])
    Rr = oos_probit(largo_panel({"pend": ss}, yy), ["pend"], pd.Period("1990-01", "M"), 18)
    check("ruido: no gana a la climatología", bss(Rr)[0] < 0.01, f"({bss(Rr)[0]:+.2%})")
    ss2 = pd.DataFrame(rng.normal(size=(600, 2)), index=meses, columns=["A", "B"])
    yy2 = (0.8 - 1.5 * ss2 + rng.normal(size=(600, 2)) < 0).astype(float)
    Rs = oos_probit(largo_panel({"pend": ss2}, yy2), ["pend"], pd.Period("1990-01", "M"), 18)
    check("señal real: skill > 0 y DM p < 0,01", bss(Rs)[0] > 0.2 and dm(Rs)[1] < 0.01, f"({bss(Rs)[0]:+.1%})")
    par = pd.DataFrame({"BETA0": [4.0], "BETA1": [0.0], "BETA2": [0.0], "BETA3": [0.0], "TAU1": [1.0], "TAU2": [5.0]})
    yc = svensson(par, np.array([0.25, 1.5, 1.75]))[0]
    check("curva plana -> forwards cercanos 0", abs((yc[2] * 1.75 - yc[1] * 1.5) / 0.25 - yc[0]) < 1e-9)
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
    panel(S, "recesion_curva.png", mostrar=not a.sin_ventana)
    print("\nPanel guardado: recesion_curva.png")


if __name__ == "__main__":
    main()
