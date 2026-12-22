"""
AURUM · Modelo 17 · Nowcast del PIB de EE. UU. con factores
===========================================================
Stock y Watson (2002), "Macroeconomic forecasting using diffusion indexes",
Journal of Business & Economic Statistics 20(2), y Giannone, Reichlin y Small
(2008), "Nowcasting", Journal of Monetary Economics 55(4).

La idea
-------
Decenas de datos mensuales (produccion, empleo, consumo, encuestas, comercio,
mercados) se mueven juntos porque los empuja el mismo ciclo. Ese ciclo comun se
extrae con componentes principales (el "factor"). Los meses que aun no se han
publicado se rellenan con el algoritmo EM (Stock y Watson), de modo que el
factor se puede calcular con los datos que hay en cada momento. Despues, una
regresion "puente" pasa el factor trimestral al crecimiento del PIB:
    PIB t/t anualizado = a + b · factores del trimestre

REGLAS DE APROBADO (fijadas ANTES de ver ningun resultado)
---------------------------------------------------------
 Nowcast hecho el ULTIMO DIA de cada trimestre, solo con los meses que ya se
 habrian publicado ese dia (retrasos de publicacion abajo). Fuera de muestra
 2000-T1 a hoy, ventana creciente. 3 factores.
 Referencias: (1) AR(1) del PIB con el ultimo trimestre publicado, (2) media historica.
 A. Error cuadratico medio menor que la mejor referencia con Diebold-Mariano
    p < 0,05, en toda la muestra Y tambien sin 2020-T2 y 2020-T3 (la pandemia
    domina el error al cuadrado).
 B. Menor error que la mejor referencia en las dos mitades: 2000-2012 y 2013-hoy.
 Si falla A o B, NO pasa.
 Limites que se dicen claro: se usan los datos revisados de hoy, no los que se
 publicaron en su dia, asi que la prueba es algo optimista.

Retrasos de publicacion supuestos (meses que tarda cada dato):
 0: confianza empresarial y del consumidor, indicador adelantado, bolsa, tipos
 1: empleo, paro, produccion industrial, manufacturas, ventas, salarios, dinero,
    consumo y renta real (BEA)
 2: exportaciones e importaciones

Datos (gratis): OCDE (indicadores clave de corto plazo) y BEA via DBnomics.
Uso:
    python3 nowcast_pib.py               # informe + panel (nowcast_pib.png)
    python3 nowcast_pib.py --test
    python3 nowcast_pib.py --sin-ventana
Requisitos: pandas, numpy, matplotlib.  Contenido educativo, no es asesoramiento.
"""

import argparse
import json
import os
import sys
import time
import urllib.request
from math import erf, sqrt

import numpy as np
import pandas as pd

CACHE = "datos_cache"
OCDE = "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_KEI@DF_KEI,4.0/USA.M......?startPeriod=1980-01&format=csvfile"
DBN = "https://api.db.nomics.world/v22/series/{}?observations=1&format=json"
INICIO_OOS = pd.Period("2000Q1", "Q")
MITAD = pd.Period("2013Q1", "Q")
COVID = [pd.Period("2020Q2", "Q"), pd.Period("2020Q3", "Q")]
R_FACTORES = 3
INICIO_PANEL = pd.Period("1985-01", "M")

# nombre: (origen, clave, transformacion, retraso en meses)
#   transformacion: "dlog" = variacion % mensual; "d" = diferencia; "nivel"
SERIES = {
    "Produccion industrial": ("ocde", ("PRVM", "IX", "Y", "_Z"), "dlog", 1),
    "Manufacturas": ("ocde", ("MANM", "IX", "Y", "_Z"), "dlog", 1),
    "Capacidad (TOCAPA)": ("ocde", ("TOCAPA", "IX", "Y", "_Z"), "dlog", 1),
    "Ventas minoristas (volumen)": ("ocde", ("TOVM", "IX", "Y", "_Z"), "dlog", 1),
    "Empleo": ("ocde", ("EMP", "PS", "Y", "_Z"), "dlog", 1),
    "Paro": ("ocde", ("UNEMP", "PT_LF", "Y", "_Z"), "d", 1),
    "Confianza empresarial": ("ocde", ("BCICP", "PB", "Y", "_Z"), "nivel", 0),
    "Confianza del consumidor": ("ocde", ("CCICP", "PB", "Y", "_Z"), "nivel", 0),
    "Indicador adelantado OCDE": ("ocde", ("LI", "IX", "AA", "_Z"), "dlog", 0),
    "Salario por hora": ("ocde", ("H_EARN", "IX", "Y", "_Z"), "dlog", 1),
    "Dinero amplio": ("ocde", ("MABM", "IX", "Y", "_Z"), "dlog", 1),
    "Exportaciones": ("ocde", ("EX", "USD", "Y", "_Z"), "dlog", 2),
    "Importaciones": ("ocde", ("IM", "USD", "Y", "_Z"), "dlog", 2),
    "Bolsa": ("ocde", ("SHARE", "GR", "_Z", "G1"), "nivel", 0),
    "Tipo a 10 años": ("ocde", ("IRLT", "PA", "_Z", "_Z"), "d", 0),
    "Tipo a 3 meses": ("ocde", ("IR3TIB", "PA", "_Z", "_Z"), "d", 0),
    "Consumo real (BEA)": ("dbn", "BEA/NIPA-T20806/DPCERX-M", "dlog", 1),
    "Renta real sin transferencias (BEA)": ("dbn", "BEA/NIPA-T20600/W875RX-M", "dlog", 1),
}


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


def descargar(url, nombre, timeout=150):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, nombre)
    if not (os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400):
        req = urllib.request.Request(url, headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)"})
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl()) as r:
            open(f, "wb").write(r.read())
    return f


def dbnomics(codigo, freq):
    f = descargar(DBN.format(codigo), codigo.replace("/", "_") + ".json")
    doc = json.load(open(f, encoding="utf-8"))["series"]["docs"][0]
    return pd.Series(doc["value"], index=pd.PeriodIndex(doc["period"], freq=freq), dtype=float).dropna()


def cargar():
    k = pd.read_csv(descargar(OCDE, "ocde_kei_usa.csv"))
    k = k[k["FREQ"] == "M"]
    crudas, retrasos, transf = {}, {}, {}
    for nombre, (origen, clave, tr, lag) in SERIES.items():
        if origen == "ocde":
            m, u, a, t = clave
            x = k[(k["MEASURE"] == m) & (k["UNIT_MEASURE"] == u) & (k["ADJUSTMENT"] == a) & (k["TRANSFORMATION"] == t)]
            s = pd.Series(x["OBS_VALUE"].values, index=pd.PeriodIndex(x["TIME_PERIOD"], freq="M"), dtype=float)
        else:
            s = dbnomics(clave, "M")
        s = s[~s.index.duplicated()].sort_index()
        if len(s) > 120:
            crudas[nombre], retrasos[nombre], transf[nombre] = s, lag, tr
    pib = dbnomics("BEA/NIPA-T10101/A191RL-Q", "Q")
    return crudas, retrasos, transf, pib


def transformar(crudas, transf):
    out = {}
    for n, s in crudas.items():
        tr = transf[n]
        out[n] = np.log(s).diff() * 100 if tr == "dlog" else (s.diff() if tr == "d" else s)
    X = pd.DataFrame(out)
    return X[X.index >= INICIO_PANEL]


# ---------------------------------------------------------------------------
# Factores con datos incompletos (EM de Stock y Watson)
# ---------------------------------------------------------------------------
def factores_em(X, r=R_FACTORES, iters=100, tol=1e-6):
    """X: meses x series con huecos. Devuelve factores (meses x r) estandarizados.
    Una serie solo entra si tiene al menos 36 meses de datos reales en la ventana."""
    X = X.loc[:, X.notna().sum() >= 36]
    Z = X.values.astype(float)
    mask = np.isnan(Z)
    mu = np.nanmean(Z, 0)
    sd = np.nanstd(Z, 0)
    sd[sd == 0] = 1
    Z = (Z - mu) / sd
    Z[mask] = 0.0
    prev = None
    for _ in range(iters):
        U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        F = U[:, :r] * S[:r]
        comun = F @ Vt[:r] + Z.mean(0)
        Z[mask] = comun[mask]
        if prev is not None and np.max(np.abs(comun - prev)) < tol:
            break
        prev = comun
    F = F / F.std(0)
    j = list(X.columns).index("Produccion industrial") if "Produccion industrial" in X.columns else 0
    for i in range(r):                                   # signo estable: sube con la produccion
        if np.corrcoef(F[:, i], Z[:, j])[0, 1] < 0:
            F[:, i] = -F[:, i]
    return pd.DataFrame(F, index=X.index, columns=[f"F{i+1}" for i in range(r)])


def corte_publicacion(X, fin_mes, retrasos):
    """Deja solo lo publicado al final del mes 'fin_mes'."""
    Xc = X.loc[:fin_mes].copy()
    for n, lag in retrasos.items():
        if n in Xc and lag > 0:
            Xc.loc[Xc.index > fin_mes - lag, n] = np.nan
    return Xc


def trimestral(F):
    return F.groupby(F.index.asfreq("Q")).mean()


# ---------------------------------------------------------------------------
# Nowcast fuera de muestra
# ---------------------------------------------------------------------------
def nowcast_en(X, retrasos, pib, q):
    """Nowcast del trimestre q con lo publicado el ultimo dia de q.
    A esas alturas ya se conoce el avance del PIB de q-1 (sale un mes despues de cerrar q-1)."""
    fin = q.asfreq("M", "end")
    Xc = corte_publicacion(X, fin, retrasos)
    Xc = Xc.reindex(pd.period_range(Xc.index[0], fin, freq="M"))
    F = trimestral(factores_em(Xc))
    d = pd.concat([pib.loc[: q - 1], F], axis=1, join="inner").dropna()
    Xb = np.column_stack([np.ones(len(d)), d[F.columns].values])
    b = np.linalg.lstsq(Xb, d.iloc[:, 0].values, rcond=None)[0]
    return float(np.r_[1.0, F.loc[q].values] @ b)


def referencias(pib, q):
    hist = pib.loc[: q - 1]
    y, y1 = hist.values[1:], hist.values[:-1]
    b = np.polyfit(y1, y, 1)
    return {"ar1": float(np.polyval(b, hist.iloc[-1])), "media": float(hist.mean())}


def oos(X, retrasos, pib):
    filas = []
    for q in pib.index[pib.index >= INICIO_OOS]:
        if q.asfreq("M", "end") > X.index[-1]:
            break
        ref = referencias(pib, q)
        filas.append({"q": q, "real": pib.loc[q], "modelo": nowcast_en(X, retrasos, pib, q), **ref})
    return pd.DataFrame(filas).set_index("q")


def dm(e_modelo, e_ref, lags=2):
    d = np.asarray(e_ref) ** 2 - np.asarray(e_modelo) ** 2
    n = len(d)
    u = d - d.mean()
    v = u @ u / n
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / n
    t = d.mean() / np.sqrt(v / n)
    return t, 1 - 0.5 * (1 + erf(t / sqrt(2)))


def rmse(R, k, msk=None):
    x = R if msk is None else R[msk]
    return float(np.sqrt(((x["real"] - x[k]) ** 2).mean()))


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def informe():
    print("Descargando datos (OCDE y BEA)...")
    crudas, retrasos, transf, pib = cargar()
    X = transformar(crudas, transf)
    print(f"  {X.shape[1]} series mensuales desde {X.index[0]} · PIB hasta {pib.index[-1]} ({pib.iloc[-1]:+.1f} %)")
    for n in X.columns:
        print(f"    {n:38s} hasta {crudas[n].index[-1]}  (retraso {retrasos[n]})")

    print("\n  Nowcast de cada trimestre desde 2000 con lo publicado ese dia (tarda un poco)...")
    R = oos(X, retrasos, pib)
    sin_covid = ~R.index.isin(COVID)
    tramos = {"2000-hoy": None, "2000-hoy sin pandemia": sin_covid, "2000-2012": R.index < MITAD,
              "2013-hoy": R.index >= MITAD}
    print("\n" + "=" * 78 + "\n NOWCAST DEL PIB · error cuadratico medio (pp anualizados)\n" + "=" * 78)
    tab = pd.DataFrame({n: {k: rmse(R, k, m) for k in ("modelo", "ar1", "media")} for n, m in tramos.items()}).T
    print("    " + tab.round(2).to_string().replace("\n", "\n    "))

    print("\n" + "=" * 78 + "\n PRUEBAS DE APROBADO (fijadas antes de ver datos)\n" + "=" * 78)
    A = True
    for nombre, m in (("2000-hoy", None), ("2000-hoy sin pandemia", sin_covid)):
        x = R if m is None else R[m]
        mejor = tab.loc[nombre, ["ar1", "media"]].idxmin()
        t, p = dm(x["real"] - x["modelo"], x["real"] - x[mejor])
        ok = tab.loc[nombre, "modelo"] < tab.loc[nombre, mejor] and p < 0.05
        A &= ok
        mejora = (1 - tab.loc[nombre, "modelo"] / tab.loc[nombre, mejor]) * 100
        print(f"  A. {nombre:22s}: {mejora:+.0f} % frente a {mejor}, t {t:.2f}, p {p:.4f}   {'PASA' if ok else 'FALLA'}")
    B = all(tab.loc[k, "modelo"] < tab.loc[k, ["ar1", "media"]].min() for k in ("2000-2012", "2013-hoy"))
    print(f"  B. Menor error en las dos mitades ...... {'PASA' if B else 'FALLA'}")
    med = R["real"].median()
    signo = (np.sign(R["real"] - med) == np.sign(R["modelo"] - med)).mean() * 100
    print(f"  (Informativo) acierta si el trimestre sale por encima o por debajo de lo normal: {signo:.0f} %")
    veredicto = "APROBADO" if (A and B) else "NO PASA"
    print(f"\n  VEREDICTO: {veredicto}")

    print("\n" + "=" * 78 + "\n HOY\n" + "=" * 78)
    q_hoy = pd.Period(pd.Timestamp.today(), "Q")
    ult_mes = X.dropna(how="all").index[-1]
    Xc = X.reindex(pd.period_range(X.index[0], q_hoy.asfreq("M", "end"), freq="M"))
    F = trimestral(factores_em(Xc))
    d = pd.concat([pib, F], axis=1, join="inner").dropna()
    b = np.linalg.lstsq(np.column_stack([np.ones(len(d)), d[F.columns].values]), d.iloc[:, 0].values, rcond=None)[0]
    rmse_rec = rmse(R[R.index >= R.index[-1] - 19], "modelo")
    hoy = {}
    for q in sorted({pib.index[-1] + 1, q_hoy}):
        if q in F.index:
            v = float(np.r_[1.0, F.loc[q].values] @ b)
            hoy[q] = v
            meses = list(pd.period_range(q.asfreq("M", "start"), q.asfreq("M", "end"), freq="M"))
            datos = int(X.reindex(meses).notna().sum().sum())
            print(f"  {q}: PIB t/t anualizado estimado {v:+.2f} % (±{1.64 * rmse_rec:.1f} con el error de los ultimos "
                  f"5 años) · {datos} de {len(meses) * X.shape[1]} datos mensuales del trimestre ya publicados")
    print(f"  Ultimo PIB publicado: {pib.index[-1]} {pib.iloc[-1]:+.1f} % · datos mensuales hasta {ult_mes}")
    return {"R": R, "tab": tab, "veredicto": veredicto, "hoy": hoy, "pib": pib, "F": F, "X": X, "rmse_rec": rmse_rec}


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
    R, tab = S["R"], S["tab"]
    ts = lambda idx: idx.to_timestamp()
    fig = plt.figure(figsize=(16, 9.4))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.26, left=0.05, right=0.98, top=0.88, bottom=0.07)
    col = UP if S["veredicto"] == "APROBADO" else DN
    txt = " · ".join(f"{q}: {v:+.1f} %" for q, v in S["hoy"].items())
    fig.text(0.05, 0.955, "AURUM · 17 · NOWCAST DEL PIB", fontsize=19, weight="bold", color=INK)
    fig.text(0.05, 0.925, f"{S['veredicto']} · error {tab.loc['2000-hoy sin pandemia', 'modelo']:.2f} pp frente a "
             f"{tab.loc['2000-hoy sin pandemia', ['ar1', 'media']].min():.2f} (sin pandemia) · nowcast: {txt}",
             fontsize=10, color=col, family="DejaVu Sans Mono")

    def tit(ax, t):
        ax.set_title(t, loc="left", color=INK, fontsize=11)

    ax = fig.add_subplot(gs[0, 0:2])
    x = R[~R.index.isin(COVID)]
    ax.bar(ts(x.index), x["real"], width=70, color=MUTE, alpha=0.7, label="PIB real (t/t anualizado)")
    ax.plot(ts(x.index), x["modelo"], color=HL, lw=1.5, marker="o", ms=3, label="nowcast el último día del trimestre")
    ax.plot(ts(x.index), x["ar1"], color=BLU, lw=0.9, ls="--", label="AR(1)")
    for q, v in S["hoy"].items():
        ax.scatter([q.to_timestamp()], [v], color=UP, s=60, zorder=5)
        ax.errorbar([q.to_timestamp()], [v], yerr=1.64 * S["rmse_rec"], fmt="none", ecolor=UP, capsize=4)
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.set_ylim(-10, 10)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left")
    ax.set_ylabel("%")
    tit(ax, "Nowcast fuera de muestra frente al dato (sin 2020-T2 y T3, fuera de escala)")

    ax = fig.add_subplot(gs[0, 2])
    ax.scatter(R["modelo"], R["real"], s=12, color=BLU, alpha=0.7)
    lim = [-10, 10]
    ax.plot(lim, lim, color=MUTE, lw=0.8, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("nowcast (%)"); ax.set_ylabel("dato real (%)")
    tit(ax, "Nowcast frente a dato")

    ax = fig.add_subplot(gs[1, 0])
    xs = R[~R.index.isin(COVID)]
    for k, c in (("ar1", BLU), ("media", PUR)):
        cum = ((xs["real"] - xs[k]) ** 2 - (xs["real"] - xs["modelo"]) ** 2).cumsum()
        ax.plot(ts(xs.index), cum, color=c, lw=1.4, label=f"frente a {k}")
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.axvline(MITAD.to_timestamp(), color=MUTE, ls="--", lw=0.8)
    ax.legend(frameon=False, fontsize=8)
    tit(ax, "Ventaja acumulada sin pandemia (sube = mejor)")

    ax = fig.add_subplot(gs[1, 1])
    F = S["F"]
    ax.plot(ts(F.index), F["F1"], color=HL, lw=1.3, label="factor 1 (ciclo)")
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.set_ylim(-4, 3)
    ax.legend(frameon=False, fontsize=8)
    tit(ax, "El ciclo común de los datos mensuales")

    ax = fig.add_subplot(gs[1, 2])
    nombres = ["2000-hoy", "2000-hoy sin pandemia", "2000-2012", "2013-hoy"]
    xx = np.arange(len(nombres))
    for i, (k, c) in enumerate((("modelo", HL), ("ar1", BLU), ("media", PUR))):
        ax.bar(xx + (i - 1) * 0.27, tab.loc[nombres, k], 0.25, color=c, label=k)
    ax.set_xticks(xx); ax.set_xticklabels(["todo", "sin pandemia", "2000-12", "2013-hoy"], fontsize=8)
    ax.set_ylabel("RMSE (pp)")
    ax.legend(frameon=False, fontsize=8)
    tit(ax, "Error por tramo")
    fig.text(0.05, 0.015, "Stock y Watson (2002); Giannone, Reichlin y Small (2008). Datos: OCDE y BEA (DBnomics). Datos revisados. Contenido educativo.",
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

    rng = np.random.default_rng(2)
    meses = pd.period_range("1985-01", "2024-12", freq="M")
    T = len(meses)
    f = np.zeros(T)
    for t in range(1, T):
        f[t] = 0.7 * f[t - 1] + rng.normal()
    cargas = rng.uniform(0.5, 1.5, 12)
    X = pd.DataFrame(np.outer(f, cargas) + rng.normal(0, 1, (T, 12)), index=meses,
                     columns=["Produccion industrial"] + [f"s{i}" for i in range(11)])
    F = factores_em(X, r=1)
    c0 = np.corrcoef(F["F1"], f)[0, 1]
    check("el EM recupera el factor verdadero (corr > 0,9)", abs(c0) > 0.9, f"({c0:.2f})")
    Xh = X.copy()
    Xh.iloc[-3:, :6] = np.nan
    Fh = factores_em(Xh, r=1)
    dif = np.abs(Fh["F1"].iloc[-3:].values - F["F1"].iloc[-3:].values).max()
    check("con la mitad de los datos de los ultimos 3 meses sin publicar, el factor apenas cambia", dif < 0.8,
          f"(máx {dif:.2f} desviaciones)")
    retrasos = {"Produccion industrial": 1, **{f"s{i}": (2 if i < 3 else 0) for i in range(11)}}
    c = corte_publicacion(X, pd.Period("2010-06", "M"), retrasos)
    check("corte: produccion de junio aun no publicada", np.isnan(c.loc[pd.Period("2010-06", "M"), "Produccion industrial"]))
    check("corte: serie con retraso 2 sin mayo ni junio", c.loc[pd.Period("2010-05", "M"):, "s0"].isna().all())
    check("corte: encuesta (retraso 0) con junio", not np.isnan(c.loc[pd.Period("2010-06", "M"), "s5"]))
    q = pd.Period("2010Q2", "Q")
    fq = trimestral(pd.DataFrame({"x": f}, index=meses))["x"]
    pib = fq * 2 + 2 + rng.normal(0, 0.5, len(fq))
    v1 = nowcast_en(X, retrasos, pib, q)
    X2 = X.copy()
    X2.loc[X2.index > q.asfreq("M", "end")] = 99.0
    pib2 = pib.copy()
    pib2[pib2.index >= q] = 99.0
    v2 = nowcast_en(X2, retrasos, pib2, q)
    check("el nowcast de un trimestre no usa datos posteriores", np.isclose(v1, v2), f"({v1:.3f} / {v2:.3f})")
    e = np.sqrt(np.mean([(nowcast_en(X, retrasos, pib, qq) - pib[qq]) ** 2 for qq in pib.index[100:130]]))
    check("con relacion real, el nowcast se acerca al ruido verdadero (0,5)", e < 1.2, f"(RMSE {e:.2f})")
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
    S["R"].to_csv("nowcast_pib_resultados.csv", index_label="trimestre")
    panel(S, "nowcast_pib.png", not a.sin_ventana)


if __name__ == "__main__":
    main()
