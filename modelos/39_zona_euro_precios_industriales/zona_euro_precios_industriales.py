"""
AURUM · Modelo 39 · Zona euro: nowcast de los precios industriales con la electricidad y el Brent
===============================================================================================
 Extensión del modelo 38 (Alemania) a la zona euro y a sus otras grandes
 economías: zona euro (EA20), Francia, Italia, España y Países Bajos.
 - BCE (Economic Bulletin 2022-2023): los precios mayoristas de la energía se
   trasladan a los precios industriales en el mismo mes y el siguiente.
 - Los mercados eléctricos de Europa continental están acoplados: el precio
   mayorista alemán sirve como referencia continental (Energinet no publica
   Francia, Italia, España ni Países Bajos).

Para qué sirve
--------------
Eurostat publica los precios industriales (IPRI) de la zona euro hacia el día 5
del segundo mes; los institutos nacionales, algo antes. Este modelo estima el
IPRI del mes de cada economía en cuanto el mes termina. El IPRI adelanta la
inflación de bienes del IPC: útil para el euro, los bonos y el BCE.

Datos (gratis, sin clave)
-------------------------
 - Eurostat (sts_inppd_m): IPRI del mercado interior, industria y energía
   (B-E36), índice 2021 = 100, sin desestacionalizar.
 - Energinet: electricidad mayorista de Alemania (zona DE), EUR/MWh.
 - EIA: Brent diario en USD; BIS: EUR por USD (media mensual).

REGLAS DE APROBADO (fijadas ANTES de ver ningún resultado)
---------------------------------------------------------
 Por país, la misma ecuación del modelo 38:
 Referencia:  π_t = efecto del mes del año + ρ·π_t-1
 Modelo:      π_t = efecto del mes del año + ρ·π_t-1 + a0·p_t + a1·p_t-1 + c0·b_t + c1·b_t-1
 (π: IPRI, p: electricidad, b: Brent en EUR; 100·Δln mensual). Estimación desde
 2001-01, ventana creciente, mínimo 60 meses; fuera de muestra desde 2008-01.
 A. Error cuadrático del panel (los 5) al menos un 10 % menor que el de la
    referencia y Clark-West (media mensual del panel, Newey-West 3) p < 0,05.
 B. Menos error en al menos 4 de los 5.
 C. Menos error del panel en 2008-2016 y en 2017-hoy, y sin 2022 sigue con
    Clark-West p < 0,05.
 Pasa si cumple A, B y C.

Uso:
    python3 zona_euro_precios_industriales.py                # informe + panel PNG
    python3 zona_euro_precios_industriales.py --test
    python3 zona_euro_precios_industriales.py --sin-ventana
Requisitos: pandas, numpy, matplotlib, xlrd.  Contenido educativo, no es asesoramiento.
"""

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from math import erf, sqrt

import numpy as np
import pandas as pd

CACHE = "datos_cache"
PAISES = {"EA20": "Zona euro", "FR": "Francia", "IT": "Italia", "ES": "España", "NL": "Países Bajos"}
URL_PPI = ("https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/sts_inppd_m?geo={g}&nace_r2=B-E36"
           "&s_adj=NSA&unit=I21&indic_bt=PRC_PRR_DOM&format=JSON&lang=EN")
API_EDS = "https://api.energidataservice.dk/dataset/"
TRAMOS = [
    ("el_DE.json", "Elspotprices", "2000-01-01", "2025-10-01", "HourUTC", "SpotPriceEUR", False),
    ("el_DA_DE.json", "DayAheadPrices", "2025-10-01", None, "TimeUTC", "DayAheadPriceEUR", True),
]
URL_BRENT = "https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls"
URL_BIS = "https://stats.bis.org/api/v1/data/WS_XRU/M.XM.EUR.A?startPeriod=1999-01&format=csv"
INICIO_EST = pd.Period("2001-01", "M")
INICIO_OOS = pd.Period("2008-01", "M")
CORTE = pd.Period("2017-01", "M")
EXTREMOS = [(pd.Period("2022-01", "M"), pd.Period("2022-12", "M"))]
MIN_TRAIN = 60
SENAL = ["p", "p1", "b", "b1"]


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


def _bajar(url, nombre, refrescar=True, timeout=300):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, nombre)
    if os.path.exists(f) and (not refrescar or time.time() - os.path.getmtime(f) < 86400):
        return f
    for intento in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)"})
            with urllib.request.urlopen(req, timeout=timeout, context=_ssl()) as r:
                datos = r.read()
            if b"429" in datos[:60] and b"statusCode" in datos[:60]:
                raise RuntimeError("429")
            open(f, "wb").write(datos)
            return f
        except Exception as e:
            if intento == 3:
                if os.path.exists(f):
                    print(f"  Aviso: no se pudo actualizar {nombre}; uso la copia guardada.")
                    return f
                raise
            time.sleep(100 if "429" in str(e) else 10)


def cargar_ppi(g):
    j = json.load(open(_bajar(URL_PPI.format(g=g), f"ppi_{g}.json"), encoding="utf-8"))
    inv = {v: k for k, v in j["dimension"]["time"]["category"]["index"].items()}
    s = pd.Series({pd.Period(inv[int(k)], "M"): float(v) for k, v in j["value"].items()}).sort_index()
    return s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))


def cargar_electricidad():
    partes = []
    for archivo, ds, ini, fin, ct, cp, refr in TRAMOS:
        q = {"start": ini, "filter": json.dumps({"PriceArea": ["DE"]}), "columns": f"{ct},{cp}", "limit": 0}
        if fin:
            q["end"] = fin
        f = _bajar(API_EDS + ds + "?" + urllib.parse.urlencode(q), archivo, refrescar=refr)
        r = pd.DataFrame(json.load(open(f, encoding="utf-8"))["records"]).dropna()
        s = pd.Series(r[cp].astype(float).values, index=pd.to_datetime(r[ct]) + pd.Timedelta(hours=1))
        s = s[s.index >= pd.Timestamp(ini)]
        if fin:
            s = s[s.index < pd.Timestamp(fin)]
        partes.append(s)
    h = pd.concat(partes).sort_index()
    h = h[~h.index.duplicated(keep="last")]
    per = h.index.to_period("M")
    dias = pd.Series(h.index.normalize(), index=h.index).groupby(per).nunique()
    return h.groupby(per).mean(), dias


def cargar_brent_eur():
    d = pd.read_excel(_bajar(URL_BRENT, "brent_eia.xls"), sheet_name="Data 1", skiprows=2)
    d.columns = ["fecha", "usd"]
    d["fecha"] = pd.to_datetime(d["fecha"])
    s = d.dropna().set_index("fecha")["usd"].astype(float)
    bm = s.groupby(s.index.to_period("M")).mean()
    x = pd.read_csv(_bajar(URL_BIS, "bis_eur.csv"), usecols=["TIME_PERIOD", "OBS_VALUE"])
    eur = pd.Series(x["OBS_VALUE"].values, index=pd.PeriodIndex(x["TIME_PERIOD"], freq="M")).sort_index()
    return (bm * eur.reindex(bm.index).ffill()).dropna()


def preparar(ppi, el, dias, brent_eur):
    fin = max(ppi.index.max(), el.index.max(), brent_eur.index.max())
    idx = pd.period_range(INICIO_EST - 2, fin, freq="M")
    pi = 100 * np.log(ppi.reindex(idx)).diff()
    p = 100 * np.log(el.reindex(idx).clip(lower=1.0)).diff()
    b = 100 * np.log(brent_eur.reindex(idx)).diff()
    D = pd.DataFrame({"pi": pi, "pi1": pi.shift(1), "p": p, "p1": p.shift(1), "b": b, "b1": b.shift(1)}, index=idx)
    D["mes_año"] = [x.month for x in idx]
    D["dias"] = dias.reindex(idx)
    return D[D.index >= INICIO_EST]


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
def dummies(df):
    return np.column_stack([(df["mes_año"].values == m).astype(float) for m in range(1, 13)])


def X_ref(df):
    return np.column_stack([dummies(df), df["pi1"]])


def X_mod(df):
    return np.column_stack([dummies(df), df["pi1"]] + [df[c] for c in SENAL])


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def oos(D, inicio=INICIO_OOS, min_train=MIN_TRAIN):
    D = D.dropna(subset=["pi", "pi1"] + SENAL)
    filas = []
    for t in D.index[D.index >= inicio]:
        tr = D[D.index < t]
        if len(tr) < min_train:
            continue
        bm, br = ols(X_mod(tr), tr["pi"].values), ols(X_ref(tr), tr["pi"].values)
        h = D.loc[[t]]
        filas.append((t, h["pi"].iloc[0], float((X_mod(h) @ bm)[0]), float((X_ref(h) @ br)[0])))
    return pd.DataFrame(filas, columns=["mes", "real", "modelo", "ref"])


def nw_t(x, lags=3):
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / sqrt(v / n) if v > 0 else np.nan


def clark_west(R):
    f = (R["real"] - R["ref"]) ** 2 - ((R["real"] - R["modelo"]) ** 2 - (R["ref"] - R["modelo"]) ** 2)
    serie = f.groupby(R["mes"]).mean().sort_index()
    t = nw_t(serie.values)
    return t, 1 - 0.5 * (1 + erf(t / sqrt(2)))


def mejora(R):
    return 1 - ((R["real"] - R["modelo"]) ** 2).mean() / ((R["real"] - R["ref"]) ** 2).mean()


def sin_extremos(R):
    m = np.ones(len(R), bool)
    for a, b in EXTREMOS:
        m &= ~((R["mes"] >= a) & (R["mes"] <= b)).values
    return R[m]


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def informe():
    el, dias = cargar_electricidad()
    brent = cargar_brent_eur()
    todos, Ds, ppis = [], {}, {}
    for g in PAISES:
        ppi = cargar_ppi(g)
        D = preparar(ppi, el, dias, brent)
        R = oos(D)
        R["pais"] = g
        todos.append(R)
        Ds[g], ppis[g] = D, ppi
    R = pd.concat(todos, ignore_index=True)
    m, (t, p) = mejora(R), clark_west(R)
    S = sin_extremos(R)
    ms, (ts, ps) = mejora(S), clark_west(S)
    m1, m2 = mejora(R[R["mes"] < CORTE]), mejora(R[R["mes"] >= CORTE])
    print("\n=== Modelo 39 · Zona euro: nowcast de los precios industriales con electricidad y Brent ===")
    print(f"  País-mes fuera de muestra: {len(R)} ({R['mes'].min()} a {R['mes'].max()})")
    print(f"  Panel: {m:+.1%} de mejora del error cuadrático   Clark-West t {t:.2f}, p {p:.6f}")
    filas, n_ok = [], 0
    for g, nom in PAISES.items():
        rg = R[R["pais"] == g]
        mg, (tg, pg) = mejora(rg), clark_west(rg)
        n_ok += mg > 0
        e_m = float(np.sqrt(((rg["real"] - rg["modelo"]) ** 2).mean()))
        e_r = float(np.sqrt(((rg["real"] - rg["ref"]) ** 2).mean()))
        filas.append((g, mg, pg, e_m, e_r))
        print(f"    {nom:<13} {mg:+7.1%}  (p {pg:.4f} · error {e_m:.2f} frente a {e_r:.2f} pp)")
    print(f"  Mitades del panel: 2008-2016 {m1:+.1%} · 2017-hoy {m2:+.1%} · sin 2022 {ms:+.1%} (p {ps:.6f})")
    A = m >= 0.10 and p < 0.05
    B = n_ok >= 4
    C = m1 > 0 and m2 > 0 and ms > 0 and ps < 0.05
    paso = A and B and C
    print(f"  A {'OK' if A else 'NO'} · B {'OK' if B else 'NO'} ({n_ok} de 5) · C {'OK' if C else 'NO'}  ->  MODELO 39 "
          f"{'APROBADO' if paso else 'NO PASA'}")

    print("\n=== Hoy ===")
    hoy = []
    for g, nom in PAISES.items():
        D, ppi = Ds[g], ppis[g]
        Dc = D.dropna(subset=["pi", "pi1"] + SENAL)
        b, br = ols(X_mod(Dc), Dc["pi"].values), ols(X_ref(Dc), Dc["pi"].values)
        rr = R[(R["pais"] == g) & (R["mes"] >= CORTE)]
        e_t = float(np.sqrt(((rr["real"] - rr["modelo"]) ** 2).mean()))
        ult = ppi.dropna().index[-1]
        pi_prev, nivel = D.loc[ult, "pi"], ppi[ult]
        print(f"  {nom}: último {ult} {D.loc[ult, 'pi']:+.2f} % m/m, {ppi[ult] / ppi[ult - 12] - 1:+.1%} interanual")
        for mes in [x for x in D.index if x > ult and np.isfinite(D.loc[x, "p"]) and np.isfinite(D.loc[x, "b"])]:
            fila = D.loc[[mes]].copy()
            fila["pi1"] = pi_prev
            nc, nr = float((X_mod(fila) @ b)[0]), float((X_ref(fila) @ br)[0])
            nivel = nivel * np.exp(nc / 100)
            ia = nivel / ppi[mes - 12] - 1
            nd = int(D.loc[mes, "dias"])
            estado = "completo" if nd >= mes.days_in_month - 1 else f"parcial ({nd} días)"
            print(f"    {mes}: {nc:+.2f} % m/m (sin energía {nr:+.2f}) -> interanual ~{ia:+.1%} (±{e_t:.2f}) · {estado}")
            hoy.append(dict(pais=g, mes=str(mes), nowcast_mm=nc, sin_energia_mm=nr, interanual_estimado=ia,
                            banda=e_t, estado=estado))
            pi_prev = nc
    pd.DataFrame(hoy).to_csv("zona_euro_precios_industriales_hoy.csv", index=False)
    return dict(R=R, filas=filas, hoy=hoy, ppis=ppis,
                res=dict(m=m, p=p, m1=m1, m2=m2, ms=ms, ps=ps, n_ok=n_ok, paso=paso))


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
    gs = fig.add_gridspec(2, 3, width_ratios=[1.4, 1, 1.1], hspace=0.42, wspace=0.3,
                          left=0.05, right=0.98, top=0.87, bottom=0.08)
    r = S["res"]
    fig.suptitle("AURUM · Modelo 39 · Zona euro: nowcast de los precios industriales con electricidad y Brent",
                 fontsize=15, fontweight="bold", x=0.02, ha="left", y=0.975)
    fig.text(0.02, 0.925, f"Panel fuera de muestra desde 2008: {r['m']:+.0%} de error cuadrático (Clark-West p {r['p']:.4f}) · "
             f"mejora en {r['n_ok']} de 5 · 2008-2016 {r['m1']:+.0%} / 2017-hoy {r['m2']:+.0%} · sin 2022 {r['ms']:+.0%} · "
             f"{'APROBADO' if r['paso'] else 'NO PASA: solo contexto'}", color="#cccccc", fontsize=10)

    def tit(ax, t):
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold", color="white")
        ax.grid(color="#222222", lw=0.6)

    colores = {"EA20": "#ffffff", "FR": "#00bfff", "IT": "#2ecc71", "ES": "#ffb000", "NL": "#ff6b6b"}
    ax = fig.add_subplot(gs[0, 0])
    for g, nom in PAISES.items():
        pp = S["ppis"][g]
        ia = (pp / pp.shift(12) - 1) * 100
        ia = ia[ia.index >= pd.Period("2019-01", "M")].dropna()
        ax.plot(ia.index.to_timestamp(), ia.values, color=colores[g], lw=1.4 if g == "EA20" else 0.9, label=nom)
        for h in [h for h in S["hoy"] if h["pais"] == g]:
            ax.scatter([pd.Period(h["mes"], "M").to_timestamp()], [h["interanual_estimado"] * 100], color=colores[g],
                       s=25, zorder=5, edgecolor="#ff4d4d")
    ax.axhline(0, color="#666666", lw=0.6)
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper left", ncol=5)
    tit(ax, "IPRI interanual (%) · puntos = nowcast")

    ax = fig.add_subplot(gs[1, 0])
    R = S["R"]
    ea = R[(R["pais"] == "EA20") & (R["mes"] >= pd.Period("2021-01", "M"))]
    x = [m.to_timestamp() for m in ea["mes"]]
    ax.bar(x, ea["real"], width=20, color="#555555", label="IPRI real zona euro (% m/m)")
    ax.plot(x, ea["modelo"], color="#ffb000", lw=1.3, label="nowcast con energía")
    ax.plot(x, ea["ref"], color="#00bfff", lw=0.8, alpha=0.7, label="sin energía")
    ax.axhline(0, color="#666666", lw=0.6)
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper right", ncol=3)
    tit(ax, "Zona euro: real y estimado fuera de muestra")

    ax = fig.add_subplot(gs[0, 1])
    f = sorted(S["filas"], key=lambda z: z[1])
    ax.barh([PAISES[z[0]] for z in f], [z[1] * 100 for z in f], color=["#2ecc71" if z[1] > 0 else "#ff4d4d" for z in f])
    ax.axvline(0, color="#888888", lw=0.7)
    ax.set_xlabel("% menos error cuadrático que sin energía")
    tit(ax, "Mejora por economía")

    ax = fig.add_subplot(gs[1, 1])
    ax.scatter(R["modelo"], R["real"], s=6, color="#ffb000", alpha=0.4)
    lim = 6
    ax.plot([-lim, lim], [-lim, lim], color="#666666", ls="--", lw=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("nowcast (% m/m)")
    ax.set_ylabel("real (% m/m)")
    tit(ax, "Nowcast frente a real (los 5)")

    ax = fig.add_subplot(gs[:, 2])
    ax.axis("off")
    ax.text(0, 0.98, "Nowcast del IPRI (% m/m · interanual)", fontsize=11, fontweight="bold", va="top")
    y = 0.91
    for g, nom in PAISES.items():
        hs = [h for h in S["hoy"] if h["pais"] == g]
        ax.text(0, y, nom, fontsize=10.5, fontweight="bold", va="top", color=colores[g])
        y -= 0.045
        for h in hs:
            col = "#ff4d4d" if h["nowcast_mm"] >= 0.5 else "#2ecc71" if h["nowcast_mm"] <= -0.5 else "#ffb000"
            ax.text(0.02, y, f"{h['mes']}: {h['nowcast_mm']:+.2f} % · ~{h['interanual_estimado']:+.1%} "
                    f"({h['estado']})", fontsize=9, va="top", color=col)
            y -= 0.04
        y -= 0.015
    txt = ("Cómo usarlo\n"
           "• El IPRI adelanta los precios de bienes del IPC:\n  IPRI al alza = presión para el BCE.\n"
           "• Electricidad: referencia alemana (mercados\n  acoplados); el modelo de cada país ajusta su\n"
           "  propia sensibilidad.")
    ax.text(0, max(y - 0.02, 0.2), txt, fontsize=9, va="top", color="#dddddd", linespacing=1.45)
    fig.text(0.02, 0.01, "Fuentes: Eurostat (sts_inppd_m, B-E36), Energinet (electricidad DE), EIA (Brent), BIS. "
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

    print("Pruebas del modelo 39")
    rng = np.random.default_rng(29)
    n = 300
    idx = pd.period_range("2000-11", periods=n, freq="M")
    pe, be = rng.normal(0, 15, n), rng.normal(0, 8, n)
    el = pd.Series(40 * np.exp(np.cumsum(pe) / 100), index=idx)
    brent = pd.Series(60 * np.exp(np.cumsum(be) / 100), index=idx)
    dias = pd.Series(30, index=idx)
    Rs = []
    for k, sens in enumerate([0.03, 0.02, 0.025, 0.015, 0.0]):
        pi = np.zeros(n)
        for t in range(1, n):
            pi[t] = 0.1 + 0.2 * pi[t - 1] + sens * pe[t] + sens * be[t] + rng.normal(0, 0.3)
        ppi = pd.Series(100 * np.exp(np.cumsum(pi) / 100), index=idx)
        R = oos(preparar(ppi, el, dias, brent))
        R["pais"] = k
        Rs.append(R)
    R = pd.concat(Rs, ignore_index=True)
    check("panel con traslado: mejora y Clark-West p < 0,01", mejora(R) > 0.1 and clark_west(R)[1] < 0.01,
          f"({mejora(R):+.1%})")
    r0 = R[R["pais"] == 4]
    check("país sin traslado: casi sin mejora", mejora(r0) < 0.03, f"({mejora(r0):+.1%})")
    check("sin_extremos quita 2022", (sin_extremos(R)["mes"].astype(str).str[:4] != "2022").all())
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
    panel(S, "zona_euro_precios_industriales.png", mostrar=not a.sin_ventana)
    print("\nPanel guardado: zona_euro_precios_industriales.png")


if __name__ == "__main__":
    main()
