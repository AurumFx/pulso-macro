"""
AURUM · Modelo 31 · Nowcast del paro de EE. UU. con las peticiones semanales de subsidio
=====================================================================================
 - Gavin y Kliesen (2002), "Unemployment insurance claims and economic activity",
   Federal Reserve Bank of St. Louis Review 84(3): las peticiones de subsidio
   adelantan el mercado laboral y el ciclo.
 - Cajner, Crane, Decker, Hamins-Puertolas y Kurz (2020), "Tracking labor market
   developments during the COVID-19 pandemic", Fed FEDS Notes: las peticiones
   semanales sirven para estimar el informe de empleo antes de que salga.

Para qué sirve
--------------
La tasa de paro sale el primer viernes del mes siguiente. Las peticiones de la
semana de referencia del informe de empleo (la semana que incluye el día 12)
salen unas tres semanas antes. Este modelo traduce esas peticiones a una
estimación de cuánto va a moverse la tasa de paro del mes, antes del dato.

Datos (gratis)
--------------
 - Departamento de Trabajo de EE. UU. (ETA 539, oui.doleta.gov): peticiones
   iniciales (c3) y continuas (c8) semanales por estado, sin desestacionalizar;
   se suman para tener el total nacional.
 - OCDE (KEI): tasa de paro de EE. UU. mensual, desestacionalizada.
Como las peticiones no están desestacionalizadas, se usa su variación interanual
(mes de referencia frente al mismo mes del año anterior) y, sobre ella, el
cambio respecto al mes anterior:
   x_t = ln(Q_t / Q_t-12) - ln(Q_t-1 / Q_t-13)
 - Continuas: semana cuyo periodo de paro (c2) cae entre el día 12 y el 18.
 - Iniciales: media de 4 semanas que termina en la semana que acaba entre el
   día 12 y el 18.

REGLAS DE APROBADO (fijadas ANTES de ver ningún resultado)
---------------------------------------------------------
Modelo:      Δu_t = a + ρ·Δu_t-1 + b1·x_continuas_t + b2·x_iniciales_t
Referencia:  Δu_t = a + ρ·Δu_t-1     (el modelo la contiene: Clark-West)
Ventana creciente (mínimo 120 meses), predicción fuera de muestra desde 2000-01;
al predecir el mes t solo se usan datos hasta t-1 (más las peticiones de t, que
se conocen antes del informe).
 A. Error cuadrático medio del modelo <= 95 % del de la referencia y prueba de
    Clark-West (Newey-West, 3 retardos) con p < 0,05.
 B. El modelo gana en 2000-2012 y en 2013-hoy.
 C. Quitando de la evaluación marzo-diciembre de 2020, sigue ganando con
    Clark-West p < 0,05.
 Pasa si cumple A, B y C.

Uso:
    python3 nowcast_paro.py                # informe + panel (nowcast_paro.png)
    python3 nowcast_paro.py --test
    python3 nowcast_paro.py --sin-ventana
Requisitos: pandas, numpy, matplotlib.  Contenido educativo, no es asesoramiento.
"""

import argparse
import os
import sys
import time
import urllib.request
from math import erf, sqrt

import numpy as np
import pandas as pd

CACHE = "datos_cache"
URL_539 = "https://oui.doleta.gov/unemploy/csv/ar539.csv"
URL_PARO = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_KEI@DF_KEI,4.0/"
            "USA.M.UNEMP....?startPeriod=1980-01&format=csvfile")
INICIO_OOS = pd.Period("2000-01", "M")
MITAD = pd.Period("2013-01", "M")
COVID = (pd.Period("2020-03", "M"), pd.Period("2020-12", "M"))
MIN_TRAIN = 120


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


def descargar(url, nombre, timeout=300):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, nombre)
    if not (os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400):
        for intento in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)"})
                with urllib.request.urlopen(req, timeout=timeout, context=_ssl()) as r:
                    open(f, "wb").write(r.read())
                break
            except Exception:
                if intento == 2:
                    raise
                time.sleep(20)
    return f


def cargar_peticiones():
    d = pd.read_csv(descargar(URL_539, "ar539.csv"), usecols=["st", "rptdate", "c2", "c3", "c8"])
    d["rptdate"] = pd.to_datetime(d["rptdate"])
    d["c2"] = pd.to_datetime(d["c2"], errors="coerce")
    sem = d.groupby("rptdate").agg(ini=("c3", "sum"), cont=("c8", "sum"), ref=("c2", "first"), n=("st", "nunique"))
    sem = sem[sem["n"] >= 50]                          # semanas completas (todos los estados)
    return sem.sort_index()


def cargar_paro():
    d = pd.read_csv(descargar(URL_PARO, "ocde_paro_usa.csv", 120))
    d = d[(d["FREQ"] == "M") & (d["UNIT_MEASURE"] == "PT_LF")]
    d["p"] = pd.PeriodIndex(d["TIME_PERIOD"], freq="M")
    s = d.groupby("p")["OBS_VALUE"].mean().sort_index()
    return s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))


def mensual_referencia(sem):
    """Valores de la semana de referencia de cada mes (la que incluye el día 12)."""
    ini4 = sem["ini"].rolling(4).mean()
    dia = sem.index.day
    r_ini = ini4[(dia >= 12) & (dia <= 18)]
    r_ini.index = r_ini.index.to_period("M")
    ref = sem["ref"]
    ok = ref.notna() & (ref.dt.day >= 12) & (ref.dt.day <= 18)
    r_cont = pd.Series(sem.loc[ok, "cont"].values, index=pd.PeriodIndex(ref[ok], freq="M"))
    m = pd.DataFrame({"ini": r_ini.groupby(level=0).last(), "cont": r_cont.groupby(level=0).last()})
    return m.reindex(pd.period_range(m.index.min(), m.index.max(), freq="M"))


def señales(m):
    g = np.log(m / m.shift(12))
    return (g - g.shift(1)).rename(columns={"ini": "x_ini", "cont": "x_cont"})


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def oos(D, inicio=INICIO_OOS, min_train=MIN_TRAIN):
    """D: columnas du, du1, x_cont, x_ini. Devuelve predicciones fuera de muestra."""
    D = D.dropna()
    filas = []
    for t in D.index[D.index >= inicio]:
        tr = D[D.index < t]
        if len(tr) < min_train:
            continue
        Xb = np.column_stack([np.ones(len(tr)), tr["du1"]])
        Xm = np.column_stack([Xb, tr["x_cont"], tr["x_ini"]])
        bb, bm = ols(Xb, tr["du"].values), ols(Xm, tr["du"].values)
        h = D.loc[t]
        pb = bb @ np.array([1, h["du1"]])
        pm = bm @ np.array([1, h["du1"], h["x_cont"], h["x_ini"]])
        filas.append((t, h["du"], pm, pb))
    return pd.DataFrame(filas, columns=["mes", "real", "modelo", "ref"]).set_index("mes")


def nw_t(x, lags=3):
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / sqrt(v / n) if v > 0 else np.nan


def clark_west(P):
    f = (P["real"] - P["ref"]) ** 2 - ((P["real"] - P["modelo"]) ** 2 - (P["ref"] - P["modelo"]) ** 2)
    t = nw_t(f.values, 3)
    return t, 1 - 0.5 * (1 + erf(t / sqrt(2)))


def ratio(P):
    return np.sqrt(((P["real"] - P["modelo"]) ** 2).mean() / ((P["real"] - P["ref"]) ** 2).mean())


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def preparar():
    sem = cargar_peticiones()
    u = cargar_paro()
    m = mensual_referencia(sem)
    X = señales(m)
    du = u.diff()
    D = pd.DataFrame({"du": du, "du1": du.shift(1)}).join(X, how="outer")
    return sem, u, m, X, D


def informe():
    sem, u, m, X, D = preparar()
    P = oos(D)
    r_all = ratio(P)
    t_all, p_all = clark_west(P)
    P1, P2 = P[P.index < MITAD], P[P.index >= MITAD]
    sin = P[(P.index < COVID[0]) | (P.index > COVID[1])]
    r_sin = ratio(sin)
    t_sin, p_sin = clark_west(sin)
    print("\n=== Modelo 31 · Nowcast de la tasa de paro de EE. UU. con peticiones semanales ===")
    print(f"  Meses fuera de muestra: {len(P)} ({P.index[0]} a {P.index[-1]})")
    print(f"  Error (RMSE) modelo / referencia: {r_all:.3f}  ->  {1 - r_all:+.1%} de mejora"
          f"   Clark-West t {t_all:.2f}, p {p_all:.4f}")
    print(f"  2000-2012: {ratio(P1):.3f}   ·   2013-hoy: {ratio(P2):.3f}")
    print(f"  Sin mar-dic 2020: {r_sin:.3f}  ({1 - r_sin:+.1%})   Clark-West t {t_sin:.2f}, p {p_sin:.4f}")
    e_mod = np.sqrt(((sin["real"] - sin["modelo"]) ** 2).mean())
    print(f"  (sin 2020) RMSE en pp: modelo {e_mod:.3f} · referencia "
          f"{np.sqrt(((sin['real'] - sin['ref']) ** 2).mean()):.3f} · 'sin cambios' {np.sqrt((sin['real'] ** 2).mean()):.3f}")
    gr = sin[sin["modelo"].abs() >= 0.1]
    acierto = (np.sign(gr["modelo"]) == np.sign(gr["real"])).mean() if len(gr) else np.nan
    print(f"  Cuando el modelo espera un movimiento de 0,1 pp o más ({len(gr)} meses): acierta la dirección el "
          f"{acierto:.0%} (los meses sin cambio cuentan como fallo)")
    A = r_all <= 0.95 and p_all < 0.05
    B = ratio(P1) < 1 and ratio(P2) < 1
    C = r_sin < 1 and p_sin < 0.05
    paso = A and B and C
    print(f"  A {'OK' if A else 'NO'} · B {'OK' if B else 'NO'} · C {'OK' if C else 'NO'}  ->  MODELO 31 "
          f"{'APROBADO' if paso else 'NO PASA'}")

    # Lectura de hoy
    Dc = D.dropna()
    bm = ols(np.column_stack([np.ones(len(Dc)), Dc["du1"], Dc["x_cont"], Dc["x_ini"]]), Dc["du"].values)
    ult_u = u.dropna().index[-1]
    sig = ult_u + 1
    ref12 = pd.Timestamp(sig.year, sig.month, 12)
    definitivo = sig in X.index and X.loc[sig].notna().all()
    if definitivo:
        xc, xi = X.loc[sig, "x_cont"], X.loc[sig, "x_ini"]
        estado = "definitivo (semana de referencia ya publicada)"
    else:                                              # provisional: última semana frente a hace 52 semanas
        w = sem.index[-1]
        ini4 = sem["ini"].rolling(4).mean()
        g_ini = np.log(ini4.iloc[-1] / ini4.loc[:w - pd.Timedelta(weeks=52)].iloc[-1])
        g_cont = np.log(sem["cont"].iloc[-1] / sem["cont"].loc[:w - pd.Timedelta(weeks=52)].iloc[-1])
        g_prev = np.log(m.loc[ult_u] / m.loc[ult_u - 12])
        xc, xi = g_cont - g_prev["cont"], g_ini - g_prev["ini"]
        estado = f"PROVISIONAL (última semana {w.date()}; la de referencia, la del {ref12.date()}, aún no está)"
    du_ult = u.diff().loc[ult_u]
    if not np.isfinite(du_ult):
        du_ult = 0.0
    pred = float(bm @ np.array([1, du_ult, xc, xi]))
    print("\n=== Hoy ===")
    print(f"  Último paro publicado: {ult_u} = {u.loc[ult_u]:.1f} % (cambio {du_ult:+.1f} pp)")
    print(f"  Peticiones (interanual, cambio frente al mes anterior): continuas {xc:+.1%} · iniciales {xi:+.1%}")
    print(f"  Nowcast {sig}: cambio {pred:+.2f} pp -> paro {u.loc[ult_u] + pred:.2f} %  "
          f"(± error típico {e_mod:.2f} pp) · {estado}")
    pd.DataFrame([dict(mes=str(sig), cambio_pp=pred, paro_estimado=u.loc[ult_u] + pred, banda_pp=e_mod,
                       estado=estado)]).to_csv("nowcast_paro_hoy.csv", index=False)
    return dict(P=P, sin=sin, res=dict(r=r_all, p=p_all, r1=ratio(P1), r2=ratio(P2), r_sin=r_sin, p_sin=p_sin,
                                       paso=paso, acierto=acierto),
                hoy=dict(mes=sig, pred=pred, u=u.loc[ult_u], ult=ult_u, banda=e_mod, estado=estado),
                X=X, u=u, b=bm)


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
    fig = plt.figure(figsize=(15, 8.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.5, 1, 1], hspace=0.4, wspace=0.3,
                          left=0.05, right=0.98, top=0.87, bottom=0.08)
    r, h = S["res"], S["hoy"]
    fig.suptitle("AURUM · Modelo 31 · Nowcast del paro de EE. UU. con las peticiones semanales de subsidio",
                 fontsize=15, fontweight="bold", x=0.02, ha="left", y=0.975)
    fig.text(0.02, 0.925, f"Fuera de muestra desde 2000: error {r['r'] - 1:+.0%} frente a un modelo solo con el "
             f"paro pasado (p {r['p']:.3f}) · sin mar-dic 2020 error {r['r_sin'] - 1:+.0%} (p {r['p_sin']:.3f}) · "
             f"{'APROBADO' if r['paso'] else 'NO PASA: no usar para operar'}", color="#cccccc", fontsize=10)

    def tit(ax, t):
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold", color="white")
        ax.grid(color="#222222", lw=0.6)

    ax = fig.add_subplot(gs[0, 0])
    P = S["P"][S["P"].index >= pd.Period("2015-01", "M")]
    P = P[(P.index < COVID[0]) | (P.index > COVID[1])]
    x = P.index.to_timestamp()
    ax.bar(x, P["real"], width=22, color="#555555", label="cambio real del paro (pp)")
    ax.plot(x, P["modelo"], color="#ffb000", lw=1.2, label="nowcast con peticiones")
    ax.plot(x, P["ref"], color="#00bfff", lw=0.8, alpha=0.7, label="solo paro pasado")
    ax.set_ylim(-0.6, 0.6)
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper left", ncol=3)
    tit(ax, "Cambio mensual del paro: real y estimado (2015-hoy, sin 2020)")

    ax = fig.add_subplot(gs[1, 0])
    X = S["X"][S["X"].index >= pd.Period("2015-01", "M")]
    xx = X.index.to_timestamp()
    ax.plot(xx, X["x_cont"].clip(-0.3, 0.3) * 100, color="#ff6b6b", lw=0.9, label="continuas")
    ax.plot(xx, X["x_ini"].clip(-0.3, 0.3) * 100, color="#2ecc71", lw=0.9, label="iniciales (media 4 semanas)")
    ax.axhline(0, color="#666666", lw=0.6)
    ax.set_ylabel("% (recortado a ±30)")
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper left", ncol=2)
    tit(ax, "Señal: cambio de la variación interanual de las peticiones")

    ax = fig.add_subplot(gs[:, 1])
    sin = S["sin"]
    ax.scatter(sin["modelo"], sin["real"], s=10, color="#ffb000", alpha=0.6)
    lim = 0.7
    ax.plot([-lim, lim], [-lim, lim], color="#666666", ls="--", lw=0.8)
    ax.set_xlim(-0.4, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("nowcast (pp)")
    ax.set_ylabel("cambio real (pp)")
    tit(ax, "Nowcast frente a real (sin 2020)")

    ax = fig.add_subplot(gs[:, 2])
    ax.axis("off")
    col = "#ff4d4d" if h["pred"] >= 0.1 else "#2ecc71" if h["pred"] <= -0.1 else "#ffb000"
    ax.text(0, 0.98, f"Nowcast {h['mes']}", fontsize=13, fontweight="bold", va="top")
    ax.text(0, 0.88, f"{h['pred']:+.2f} pp", fontsize=30, fontweight="bold", color=col, va="top")
    ax.text(0, 0.74, f"paro estimado {h['u'] + h['pred']:.2f} %  (±{h['banda']:.2f})\n"
            f"último publicado {h['ult']}: {h['u']:.1f} %", fontsize=10, va="top", color="#dddddd")
    est = "PROVISIONAL" if "PROVISIONAL" in h["estado"] else "definitivo"
    ax.text(0, 0.62, f"Estado: {est}", fontsize=9.5, va="top", color="#ffb000" if est == "PROVISIONAL" else "#2ecc71")
    txt = ("Cómo usarlo\n"
           "• La semana que incluye el día 12 es la de\n  referencia del informe de empleo. Sus peticiones\n"
           "  salen ~3 semanas antes del dato de paro.\n"
           "• Si el nowcast se separa del consenso, hay\n  margen para una sorpresa en el dato.\n"
           "• Paro por encima de lo esperado = dólar y\n  rentabilidades a la baja, Fed más cerca de recortar.\n"
           f"• Acierta la dirección el {r['acierto']:.0%} de las veces\n  que espera un movimiento de 0,1 pp o más.")
    ax.text(0, 0.52, txt, fontsize=9.2, va="top", color="#dddddd", linespacing=1.45)
    fig.text(0.02, 0.01, "Fuentes: Departamento de Trabajo de EE. UU. (ETA 539), OCDE (KEI). "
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

    print("Pruebas del modelo 31")
    dias = pd.date_range("2024-01-06", "2024-12-28", freq="7D")       # sábados
    sem = pd.DataFrame({"ini": np.arange(len(dias)) + 100.0, "cont": np.arange(len(dias)) + 1000.0,
                        "ref": dias - pd.Timedelta(days=7), "n": 53}, index=dias)
    m = mensual_referencia(sem)
    fila = sem.index.get_loc(pd.Timestamp("2024-03-16"))
    check("iniciales de marzo = media de 4 semanas hasta el 16-mar",
          abs(m.loc[pd.Period("2024-03", "M"), "ini"] - sem["ini"].iloc[fila - 3:fila + 1].mean()) < 1e-9)
    check("continuas de marzo = periodo de paro del 16-mar (informe del 23-mar)",
          m.loc[pd.Period("2024-03", "M"), "cont"] == sem.loc[pd.Timestamp("2024-03-23"), "cont"])
    idx = pd.period_range("2010-01", periods=48, freq="M")
    est = pd.DataFrame({"ini": np.tile(np.arange(12) + 10.0, 4), "cont": np.tile(np.arange(12) + 50.0, 4)}, index=idx)
    check("estacionalidad pura no da señal", np.allclose(señales(est).dropna().values, 0))
    rng = np.random.default_rng(5)
    n = 400
    xc, xi = rng.normal(0, 0.05, n), rng.normal(0, 0.05, n)
    du = np.zeros(n)
    for t in range(1, n):
        du[t] = 0.1 * du[t - 1] + 1.5 * xc[t] + 0.8 * xi[t] + rng.normal(0, 0.08)
    idx = pd.period_range("1980-01", periods=n, freq="M")
    D = pd.DataFrame({"du": du, "du1": np.r_[np.nan, du[:-1]], "x_cont": xc, "x_ini": xi}, index=idx)
    P = oos(D, inicio=idx[200])
    check("señal real: gana con Clark-West p < 0,01", ratio(P) < 0.9 and clark_west(P)[1] < 0.01, f"({ratio(P):.3f})")
    D2 = D.copy()
    D2["x_cont"], D2["x_ini"] = rng.normal(0, 0.05, n), rng.normal(0, 0.05, n)
    D2["du"] = 0.1 * D2["du1"].fillna(0) + rng.normal(0, 0.1, n)
    P2 = oos(D2, inicio=idx[200])
    check("ruido: no gana", ratio(P2) > 0.99, f"({ratio(P2):.3f})")
    check("fuera de muestra desde el inicio pedido", P.index.min() == idx[200] and len(P) == n - 200)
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
    panel(S, "nowcast_paro.png", mostrar=not a.sin_ventana)
    print("\nPanel guardado: nowcast_paro.png")


if __name__ == "__main__":
    main()
