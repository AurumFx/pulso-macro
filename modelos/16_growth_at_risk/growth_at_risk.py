"""
AURUM · Modelo 16 · Growth-at-Risk (crecimiento en riesgo)
==========================================================
Adrian, Boyarchenko y Giannone (2019), "Vulnerable growth", American Economic
Review 109(4). Lo usan el FMI (Global Financial Stability Report) y la Fed.

La idea
-------
En vez de una sola prevision del PIB, se estima la distribucion entera del
crecimiento futuro con regresiones por cuantiles:
    cuantil_τ( crecimiento de los proximos h trimestres ) = a_τ + b_τ · NFCI + c_τ · PIB actual
El hallazgo del paper: las condiciones financieras (NFCI) mueven sobre todo la
COLA IZQUIERDA. Cuando se tensan, el escenario malo (cuantil del 5 %) empeora
mucho mas que el central. Esa cola es el "Growth-at-Risk".

REGLAS DE APROBADO (fijadas ANTES de ver ningun resultado)
---------------------------------------------------------
 Horizonte principal: crecimiento medio de los 4 trimestres siguientes.
 Fuera de muestra desde 1990-T1, ventana creciente, solo con datos de cada momento.
 Referencias para el cuantil del 5 %: (1) el cuantil historico sin modelo y
 (2) la regresion por cuantiles SOLO con el PIB actual (sin condiciones financieras).
 A. Perdida de cuantil (pinball, τ = 0,05) menor que la mejor referencia, con
    prueba de Diebold-Mariano p < 0,05.
 B. Perdida menor que la mejor referencia en las dos mitades: 1990-2007 y 2008-hoy.
 C. Cobertura: el crecimiento real cae por debajo del cuantil del 5 % entre el
    2 % y el 10 % de las veces, y la prueba de Kupiec no lo rechaza (p > 0,05).
 Pasa si cumple A, B y C. D (matiza): tambien mejora a 1 trimestre.
 Limites: el PIB y el NFCI se revisan; se usa la version actual, no la de cada dia.

Datos (gratis):
 - PIB real de EE. UU., crecimiento trimestral anualizado (BEA, via DBnomics).
 - NFCI de la Fed de Chicago (semanal): FRED si responde; si no, el archivo de
   la Fed de Chicago.

Uso:
    python3 growth_at_risk.py              # informe + panel (growth_at_risk.png)
    python3 growth_at_risk.py --test
    python3 growth_at_risk.py --sin-ventana
Requisitos: pandas, numpy, matplotlib.  Contenido educativo, no es asesoramiento.
"""

import argparse
import json
import os
import sys
import time
import urllib.request
from math import erf, log, sqrt

import numpy as np
import pandas as pd

CACHE = "datos_cache"
URL_PIB = "https://api.db.nomics.world/v22/series/BEA/NIPA-T10101/A191RL-Q?observations=1&format=json"
URL_NFCI_FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=NFCI"
URL_NFCI_CHI = "https://www.chicagofed.org/-/media/publications/nfci/nfci-data-series-csv.csv"
INICIO_OOS = pd.Period("1990Q1", "Q")
MITAD = pd.Period("2008Q1", "Q")
CUANTILES = [0.05, 0.25, 0.50, 0.75, 0.95]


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


def descargar(url, nombre, timeout=90):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, nombre)
    if not (os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400):
        req = urllib.request.Request(url, headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)"})
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl()) as r:
            open(f, "wb").write(r.read())
    return f


def cargar_pib():
    d = json.load(open(descargar(URL_PIB, "pib_bea.json"), encoding="utf-8"))
    doc = d["series"]["docs"][0]
    s = pd.Series(doc["value"], index=pd.PeriodIndex(doc["period"], freq="Q"), dtype=float)
    return s.dropna()


def cargar_nfci():
    """Semanal. Primero FRED (al dia); si no responde, el archivo de la Fed de Chicago."""
    try:
        d = pd.read_csv(descargar(URL_NFCI_FRED, "nfci_fred.csv", timeout=25))
        d.columns = ["fecha", "NFCI"]
        fuente = "FRED"
    except Exception:
        d = pd.read_csv(descargar(URL_NFCI_CHI, "nfci_chicago.csv"))
        d = d[["Friday_of_Week", "NFCI"]].rename(columns={"Friday_of_Week": "fecha"})
        d["fecha"] = pd.to_datetime(d["fecha"], format="%m/%d/%Y")
        fuente = "Fed de Chicago"
    d["fecha"] = pd.to_datetime(d["fecha"])
    s = pd.to_numeric(d.set_index("fecha")["NFCI"], errors="coerce").dropna().sort_index()
    return s, fuente


def preparar(pib, nfci_sem, h):
    """Fila t: lo que se sabe cuando se publica el PIB del trimestre t. Objetivo: media de t+1..t+h."""
    nfci = nfci_sem.groupby(nfci_sem.index.to_period("Q")).mean()
    obj = sum(pib.shift(-k) for k in range(1, h + 1)) / h
    return pd.DataFrame({"pib": pib, "nfci": nfci.reindex(pib.index), "obj": obj})


# ---------------------------------------------------------------------------
# Regresion por cuantiles (algoritmo MM de Hunter y Lange, solo numpy)
# ---------------------------------------------------------------------------
def qreg(X, y, tau, iters=500, tol=1e-9):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    eps = 1e-6 * max(1.0, np.abs(y).mean())
    for _ in range(iters):
        r = y - X @ b
        w = 1.0 / (eps + np.abs(r))
        XtW = X.T * w
        b_new = np.linalg.solve(XtW @ X, XtW @ y + (2 * tau - 1) * X.sum(0))
        if np.max(np.abs(b_new - b)) < tol:
            b = b_new
            break
        b = b_new
    return b


def pinball(y, q, tau):
    u = np.asarray(y) - np.asarray(q)
    return np.where(u >= 0, tau * u, (tau - 1) * u)


def diseño(df, con_nfci=True):
    cols = [np.ones(len(df)), df["pib"].values]
    if con_nfci:
        cols.append(df["nfci"].values)
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# Fuera de muestra
# ---------------------------------------------------------------------------
def oos(df, h, tau=0.05):
    filas = []
    for t in df.index[(df.index >= INICIO_OOS) & df["obj"].notna() & df["nfci"].notna()]:
        train = df.loc[: t - h].dropna()            # objetivos ya conocidos en t
        x = df.loc[[t]]
        b_full = qreg(diseño(train), train["obj"], tau)
        b_pib = qreg(diseño(train, False), train["obj"], tau)
        filas.append({"t": t, "real": df.loc[t, "obj"],
                      "modelo": (diseño(x) @ b_full)[0],
                      "solo_pib": (diseño(x, False) @ b_pib)[0],
                      "historico": np.quantile(train["obj"], tau),
                      "nfci": df.loc[t, "nfci"]})
    return pd.DataFrame(filas).set_index("t")


def dm_perdidas(l_modelo, l_ref, lags):
    d = np.asarray(l_ref) - np.asarray(l_modelo)
    n = len(d)
    u = d - d.mean()
    v = u @ u / n
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / n
    t = d.mean() / np.sqrt(v / n)
    return t, 1 - 0.5 * (1 + erf(t / sqrt(2)))


def kupiec(aciertos, n, p=0.05):
    x = aciertos
    if x in (0, n):
        lr = -2 * (n * log(1 - p) if x == 0 else n * log(p))
    else:
        ph = x / n
        lr = -2 * ((n - x) * log(1 - p) + x * log(p) - (n - x) * log(1 - ph) - x * log(ph))
    return 1 - erf(sqrt(lr / 2))                    # chi-cuadrado con 1 grado de libertad


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def evaluar(R, tau):
    out = {}
    for nombre, msk in (("1990-hoy", R.index >= INICIO_OOS), ("1990-2007", R.index < MITAD),
                        ("2008-hoy", R.index >= MITAD)):
        x = R[msk]
        out[nombre] = {k: pinball(x["real"], x[k], tau).mean() for k in ("modelo", "solo_pib", "historico")}
    return pd.DataFrame(out).T


def informe():
    print("Descargando datos (BEA y NFCI)...")
    pib = cargar_pib()
    nfci, fuente = cargar_nfci()
    print(f"  PIB hasta {pib.index[-1]} ({pib.iloc[-1]:+.1f} % anualizado) · NFCI ({fuente}) hasta "
          f"{nfci.index[-1]:%Y-%m-%d} ({nfci.iloc[-1]:+.3f})")
    if nfci.index[-1] < pd.Timestamp.today() - pd.Timedelta(days=40):
        print("  AVISO: el NFCI no esta al dia (FRED no respondio). La lectura de 'hoy' usa su ultimo dato.")
    S = {"pib": pib, "nfci": nfci, "fuente": fuente}

    print("\n" + "=" * 78 + "\n ¿MEJORA EL NFCI LA COLA IZQUIERDA DEL CRECIMIENTO? (fuera de muestra, τ = 5 %)\n" + "=" * 78)
    res = {}
    for h in (4, 1):
        df = preparar(pib, nfci, h)
        R = oos(df, h)
        ev = evaluar(R, 0.05)
        res[h] = (df, R, ev)
        print(f"\n  Horizonte {h} trimestre(s) · {len(R)} trimestres · perdida de cuantil media (menor = mejor):")
        print("    " + ev.round(4).to_string().replace("\n", "\n    "))

    df4, R4, ev4 = res[4]
    print("\n" + "=" * 78 + "\n PRUEBAS DE APROBADO (fijadas antes de ver datos)\n" + "=" * 78)
    mejor = ev4.loc["1990-hoy", ["solo_pib", "historico"]].idxmin()
    t, p = dm_perdidas(pinball(R4["real"], R4["modelo"], 0.05), pinball(R4["real"], R4[mejor], 0.05), lags=4)
    A = ev4.loc["1990-hoy", "modelo"] < ev4.loc["1990-hoy", mejor] and p < 0.05
    B = all(ev4.loc[k, "modelo"] < ev4.loc[k, ["solo_pib", "historico"]].min() for k in ("1990-2007", "2008-hoy"))
    hits = int((R4["real"] < R4["modelo"]).sum())
    cob = hits / len(R4) * 100
    pk = kupiec(hits, len(R4))
    C = 2 <= cob <= 10 and pk > 0.05
    mejora = (1 - ev4.loc["1990-hoy", "modelo"] / ev4.loc["1990-hoy", mejor]) * 100
    print(f"  Mejor referencia a 4 trimestres: {mejor.replace('_', ' ')}.")
    print(f"  A. Menor perdida y Diebold-Mariano p < 0,05 ... {mejora:+.0f} %, t {t:.2f}, p {p:.3f}   {'PASA' if A else 'FALLA'}")
    print(f"  B. Menor perdida en las dos mitades .......... {'PASA' if B else 'FALLA'}")
    print(f"  C. Cobertura del 5 % ......................... {hits} de {len(R4)} ({cob:.1f} %), Kupiec p {pk:.2f}   "
          f"{'PASA' if C else 'FALLA'}")
    ev1 = res[1][2]
    D = ev1.loc["1990-hoy", "modelo"] < ev1.loc["1990-hoy", ["solo_pib", "historico"]].min()
    print(f"  D. Tambien mejora a 1 trimestre .............. {'PASA' if D else 'MATIZA'}")
    veredicto = "APROBADO" if (A and B and C) else "NO PASA"
    print(f"\n  VEREDICTO: {veredicto}")

    print("\n" + "=" * 78 + "\n LA FORMA DEL RIESGO (toda la muestra, 4 trimestres)\n" + "=" * 78)
    d = df4.dropna()
    coefs = {}
    for tau in CUANTILES:
        b = qreg(diseño(d), d["obj"], tau)
        coefs[tau] = b
        print(f"  cuantil {tau:4.0%}: {b[0]:+.2f} {b[1]:+.2f} x PIB actual {b[2]:+.2f} x NFCI")
    print("  Si el coeficiente del NFCI es mucho mas negativo en el 5 % que en el 95 %, las tensiones")
    print("  financieras empeoran sobre todo el escenario malo (la tesis del paper).")

    print("\n" + "=" * 78 + "\n HOY · distribucion del crecimiento medio de los proximos 4 trimestres\n" + "=" * 78)
    q_actual = pib.index[-1]
    nfci_q = nfci.groupby(nfci.index.to_period("Q")).mean()
    nf = nfci_q.loc[:q_actual].iloc[-1]
    x = np.array([1.0, pib.iloc[-1], nf])
    qs = dict(zip(CUANTILES, np.sort([float(x @ coefs[tau]) for tau in CUANTILES])))   # sin cuantiles cruzados
    for tau, v in qs.items():
        print(f"  cuantil {tau:4.0%}: {v:+.2f} % anualizado")
    xs, ys = np.array(list(qs.values())), np.array(CUANTILES)
    prob_neg = float(np.interp(0.0, xs, ys, left=0.0, right=1.0)) * 100
    txt_prob = "menor del 5 %" if xs[0] > 0 else ("mayor del 95 %" if xs[-1] < 0 else f"≈ {prob_neg:.0f} %")
    print(f"  Con PIB {pib.iloc[-1]:+.1f} % ({q_actual}) y NFCI {nf:+.3f}: probabilidad de crecimiento negativo "
          f"{txt_prob} · Growth-at-Risk (5 %) = {qs[0.05]:+.2f} %")
    pct = (df4["nfci"].dropna() < nf).mean() * 100
    print(f"  El NFCI usado esta en el percentil {pct:.0f} de su historia (negativo = condiciones holgadas).")
    S.update({"res": res, "veredicto": veredicto, "coefs": coefs, "qs": qs, "prob_neg": prob_neg, "txt_prob": txt_prob,
              "mejora": mejora, "p": p, "cob": cob, "nf_hoy": nf})
    return S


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
    df4, R4, _ = S["res"][4]
    fig = plt.figure(figsize=(16, 9.4))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.26, left=0.05, right=0.98, top=0.88, bottom=0.07)
    col = UP if S["veredicto"] == "APROBADO" else DN
    fig.text(0.05, 0.955, "AURUM · 16 · GROWTH-AT-RISK", fontsize=19, weight="bold", color=INK)
    fig.text(0.05, 0.925, f"{S['veredicto']} · GaR 5 % hoy {S['qs'][0.05]:+.2f} % · mediana {S['qs'][0.5]:+.2f} % · "
             f"P(crecimiento < 0) {S['txt_prob']} · NFCI: {S['fuente']}", fontsize=10, color=col,
             family="DejaVu Sans Mono")
    ts = lambda idx: idx.to_timestamp()

    def tit(ax, t):
        ax.set_title(t, loc="left", color=INK, fontsize=11)

    ax = fig.add_subplot(gs[0, 0:2])
    ax.plot(ts(R4.index), R4["real"], color=INK, lw=1.2, label="crecimiento real (4 trimestres siguientes)")
    ax.plot(ts(R4.index), R4["modelo"], color=HL, lw=1.4, label="GaR 5 % con NFCI (fuera de muestra)")
    ax.plot(ts(R4.index), R4["solo_pib"], color=BLU, lw=1.0, ls="--", label="5 % solo con PIB")
    hit = R4["real"] < R4["modelo"]
    ax.scatter(ts(R4.index[hit]), R4["real"][hit], color=DN, s=30, zorder=5, label="cae por debajo")
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    ax.set_ylabel("% anualizado")
    tit(ax, f"Cola izquierda fuera de muestra (cobertura {S['cob']:.1f} %, objetivo 5 %)")

    ax = fig.add_subplot(gs[0, 2])
    cf = S["coefs"]
    ax.bar([f"{t:.0%}" for t in CUANTILES], [cf[t][2] for t in CUANTILES],
           color=[DN if cf[t][2] < 0 else UP for t in CUANTILES])
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.set_xlabel("cuantil"); ax.set_ylabel("pp por punto de NFCI")
    tit(ax, "Efecto del NFCI en cada cuantil")

    ax = fig.add_subplot(gs[1, 0])
    for k, c in (("solo_pib", BLU), ("historico", PUR)):
        cum = (pinball(R4["real"], R4[k], 0.05) - pinball(R4["real"], R4["modelo"], 0.05)).cumsum()
        ax.plot(ts(R4.index), cum, color=c, lw=1.4, label=f"frente a {k.replace('_', ' ')}")
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.axvline(MITAD.to_timestamp(), color=MUTE, ls="--", lw=0.8)
    ax.legend(frameon=False, fontsize=8)
    tit(ax, "Ventaja acumulada (sube = mejor)")

    ax = fig.add_subplot(gs[1, 1])
    n = S["nfci"]
    ax.plot(n.index, n, color=PUR, lw=1.0)
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.fill_between(n.index, 0, n, where=n > 0, color=DN, alpha=0.25, lw=0)
    ax.set_ylabel("NFCI (> 0: más tensión que la media)")
    tit(ax, "Condiciones financieras (NFCI)")

    ax = fig.add_subplot(gs[1, 2])
    qs = S["qs"]
    xs = np.array(list(qs.values()))
    ax.plot(xs, CUANTILES, color=HL, lw=2, marker="o")
    ax.axvline(0, color=DN, lw=1, ls="--")
    for t, v in qs.items():
        ax.text(v, t + 0.03, f"{v:+.1f}", ha="center", fontsize=8, color=INK)
    ax.set_xlabel("crecimiento medio próximos 4 trimestres (% anualizado)")
    ax.set_ylabel("probabilidad acumulada")
    tit(ax, f"Hoy: P(crecimiento < 0) {S['txt_prob']}")
    fig.text(0.05, 0.015, "Adrian, Boyarchenko y Giannone (2019). Datos: BEA (vía DBnomics) y Fed de Chicago (NFCI). Contenido educativo.",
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

    rng = np.random.default_rng(11)
    y = rng.standard_t(4, 2000)
    for tau in (0.05, 0.5, 0.9):
        b = qreg(np.ones((2000, 1)), y, tau)[0]
        check(f"solo constante -> cuantil {tau:.0%} de la muestra", abs(b - np.quantile(y, tau)) < 0.02,
              f"({b:.3f} frente a {np.quantile(y, tau):.3f})")
    X = np.column_stack([np.ones(500), rng.normal(size=500)])
    yy = 1 + 2 * X[:, 1] + rng.normal(size=500) * (1 + 0.5 * (X[:, 1] < 0))
    b = qreg(X, yy, 0.1)
    base = pinball(yy, X @ b, 0.1).sum()
    peor = min(pinball(yy, X @ (b + rng.normal(0, 0.05, 2)), 0.1).sum() for _ in range(200))
    check("la solucion es un minimo (200 perturbaciones no mejoran)", peor >= base - 1e-6)
    f = rng.normal(size=3000)
    yy = 2 + rng.normal(size=3000) - 1.5 * np.maximum(f, 0) * rng.exponential(1, 3000)
    Xf = np.column_stack([np.ones(3000), f])
    b5, b95 = qreg(Xf, yy, 0.05)[1], qreg(Xf, yy, 0.95)[1]
    check("detecta que la variable empeora la cola izquierda mas que la derecha", b5 < b95 - 0.5,
          f"(5 %: {b5:+.2f} · 95 %: {b95:+.2f})")
    idx = pd.period_range("1971Q1", periods=220, freq="Q")
    pib = pd.Series(rng.normal(2.5, 3, 220), index=idx)
    nf_sem = pd.Series(rng.normal(0, 1, 220 * 13), index=pd.date_range("1971-01-08", periods=220 * 13, freq="W-FRI"))
    df = preparar(pib, nf_sem, 4)
    R = oos(df, 4)
    t = R.index[20]
    df2 = df.copy()
    df2.loc[df2.index > t, ["pib", "nfci", "obj"]] = 50.0
    R2 = oos(df2, 4)
    check("la prediccion de un trimestre no usa datos posteriores", np.isclose(R.loc[t, "modelo"], R2.loc[t, "modelo"]))
    check("Kupiec: 5 aciertos de 100 al 5 % no se rechaza", kupiec(5, 100) > 0.9, f"(p {kupiec(5, 100):.2f})")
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
    S["res"][4][1].to_csv("growth_at_risk_resultados.csv", index_label="trimestre")
    panel(S, "growth_at_risk.png", not a.sin_ventana)


if __name__ == "__main__":
    main()
