"""
AURUM · Modelo 38 · Alemania: nowcast de los precios industriales con la electricidad y el Brent
==============================================================================================
 - Destatis, "Erzeugerpreisindex gewerblicher Produkte": la energía (electricidad,
   gas, productos petrolíferos) pesa mucho en el índice de precios industriales
   alemán y explica la mayor parte de sus movimientos mensuales.
 - Bundesbank (Monatsbericht 2022-2023): los precios mayoristas de la energía se
   trasladan a los precios industriales en el mismo mes y el siguiente, y de ahí
   a los precios de consumo de bienes con más retraso.

Para qué sirve
--------------
Destatis publica los precios industriales (IPRI) hacia el día 20 del mes
siguiente. La electricidad mayorista alemana y el Brent cotizan cada día. Este
modelo estima el IPRI del mes antes del dato. El IPRI adelanta la inflación de
bienes del IPC: útil para el euro, el Bund y las expectativas sobre el BCE.

Datos (gratis, sin clave)
-------------------------
 - Eurostat (sts_inppd_m): precios industriales de Alemania en el mercado
   interior, industria y energía (B-E36), índice 2021 = 100, sin
   desestacionalizar, desde 1976.
 - Energinet (Energi Data Service): electricidad mayorista de Alemania (zona DE),
   EUR/MWh, horaria desde 2000 y cada 15 minutos desde octubre de 2025.
 - EIA: Brent diario en USD; BIS: EUR por USD (media mensual).

REGLAS DE APROBADO (fijadas ANTES de ver ningún resultado)
---------------------------------------------------------
 π_t = 100·Δln IPRI_t (mensual, sin desestacionalizar)
 p_t = 100·Δln(media mensual de la electricidad mayorista, EUR)
 b_t = 100·Δln(media mensual del Brent en EUR)
 Referencia:  π_t = efecto del mes del año + ρ·π_t-1
 Modelo:      π_t = efecto del mes del año + ρ·π_t-1 + a0·p_t + a1·p_t-1 + c0·b_t + c1·b_t-1
 (anidado: Clark-West). Estimación desde 2001-01, ventana creciente, mínimo 60
 meses; fuera de muestra desde 2008-01.
 A. Error cuadrático medio al menos un 10 % menor que el de la referencia y
    Clark-West (Newey-West, 3 retardos) con p < 0,05.
 B. Menos error en 2008-2016 y en 2017-hoy.
 C. Quitando todo 2022 (crisis energética), sigue ganando con Clark-West
    p < 0,05.
 Pasa si cumple A, B y C.

Uso:
    python3 alemania_precios_industriales.py                # informe + panel PNG
    python3 alemania_precios_industriales.py --test
    python3 alemania_precios_industriales.py --sin-ventana
Requisitos: pandas, numpy, matplotlib, xlrd.  Contenido educativo, no es asesoramiento.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from math import erf, sqrt

import numpy as np
import pandas as pd

CACHE = "datos_cache"
URL_PPI = ("https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/sts_inppd_m?geo=DE&nace_r2=B-E36"
           "&s_adj=NSA&unit=I21&indic_bt=PRC_PRR_DOM&format=JSON&lang=EN")
API_EDS = "https://api.energidataservice.dk/dataset/"
TRAMOS = [  # (archivo, dataset, inicio, fin, col_tiempo, col_precio, refrescar)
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
                raise RuntimeError("429")                      # Energinet: límite de peticiones
            open(f, "wb").write(datos)
            return f
        except Exception as e:
            if intento == 3:
                if os.path.exists(f):
                    print(f"  Aviso: no se pudo actualizar {nombre}; uso la copia guardada.")
                    return f
                raise
            time.sleep(100 if "429" in str(e) else 10)          # Energinet pide esperar ~90 s


def cargar_ppi():
    j = json.load(open(_bajar(URL_PPI, "eurostat_ppi_de.json"), encoding="utf-8"))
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
    return h.groupby(per).mean(), dias, h


def cargar_brent():
    d = pd.read_excel(_bajar(URL_BRENT, "brent_eia.xls"), sheet_name="Data 1", skiprows=2)
    d.columns = ["fecha", "usd"]
    d["fecha"] = pd.to_datetime(d["fecha"])
    d = d.dropna()
    s = d.set_index("fecha")["usd"].astype(float)
    return s.groupby(s.index.to_period("M")).mean(), s


def cargar_eurusd():
    d = pd.read_csv(_bajar(URL_BIS, "bis_eur.csv"), usecols=["TIME_PERIOD", "OBS_VALUE"])
    return pd.Series(d["OBS_VALUE"].values, index=pd.PeriodIndex(d["TIME_PERIOD"], freq="M")).sort_index()  # EUR/USD


def preparar(ppi, el, dias, brent_usd, eur_por_usd):
    brent_eur = (brent_usd * eur_por_usd.reindex(brent_usd.index).ffill()).dropna()
    fin = max(ppi.index.max(), el.index.max(), brent_eur.index.max())
    idx = pd.period_range(INICIO_EST - 2, fin, freq="M")
    pi = 100 * np.log(ppi.reindex(idx)).diff()
    p = 100 * np.log(el.reindex(idx).clip(lower=1.0)).diff()
    b = 100 * np.log(brent_eur.reindex(idx)).diff()
    D = pd.DataFrame({"pi": pi, "pi1": pi.shift(1), "p": p, "p1": p.shift(1), "b": b, "b1": b.shift(1)}, index=idx)
    D["mes_año"] = [x.month for x in idx]
    D["dias"] = dias.reindex(idx)
    D["el"] = el.reindex(idx)
    D["brent_eur"] = brent_eur.reindex(idx)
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
    t = nw_t(f.values)
    return t, 1 - 0.5 * (1 + erf(t / sqrt(2)))


def mejora(P):
    return 1 - ((P["real"] - P["modelo"]) ** 2).mean() / ((P["real"] - P["ref"]) ** 2).mean()


def rmse(P, col):
    return float(np.sqrt(((P["real"] - P[col]) ** 2).mean()))


def sin_extremos(P):
    m = np.ones(len(P), bool)
    for a, b in EXTREMOS:
        m &= ~((P.index >= a) & (P.index <= b))
    return P[m]


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def informe():
    ppi = cargar_ppi()
    el, dias, horas = cargar_electricidad()
    brent_m, brent_d = cargar_brent()
    eur = cargar_eurusd()
    D = preparar(ppi, el, dias, brent_m, eur)
    P = oos(D)
    m, (t, p) = mejora(P), clark_west(P)
    P1, P2 = P[P.index < CORTE], P[P.index >= CORTE]
    S = sin_extremos(P)
    ms, (ts, ps) = mejora(S), clark_west(S)
    print("\n=== Modelo 38 · Alemania: nowcast de los precios industriales con electricidad y Brent ===")
    print(f"  IPRI hasta {ppi.dropna().index[-1]} · electricidad hasta {horas.index.max()} · Brent hasta "
          f"{brent_d.index.max().date()} · EUR/USD hasta {eur.index[-1]}")
    print(f"  Meses fuera de muestra: {len(P)} ({P.index[0]} a {P.index[-1]})")
    print(f"  Error cuadrático: {m:+.1%} de mejora frente a la referencia   Clark-West t {t:.2f}, p {p:.6f}")
    print(f"  2008-2016: {mejora(P1):+.1%} · 2017-hoy: {mejora(P2):+.1%}")
    print(f"  Sin 2022: {ms:+.1%}   Clark-West t {ts:.2f}, p {ps:.6f}")
    print(f"  Error típico (pp de IPRI mensual): modelo {rmse(P, 'modelo'):.3f} · referencia {rmse(P, 'ref'):.3f}")
    grandes = P[(P["modelo"] - P["ref"]).abs() >= 0.2]
    acierto = float((np.sign(grandes["modelo"] - grandes["ref"]) == np.sign(grandes["real"] - grandes["ref"])).mean()) \
        if len(grandes) else np.nan
    print(f"  Cuando la energía separa el nowcast 0,2 pp o más de la referencia ({len(grandes)} meses): el dato real "
          f"cae de su lado el {acierto:.0%} de las veces")
    A = m >= 0.10 and p < 0.05
    B = mejora(P1) > 0 and mejora(P2) > 0
    C = ms > 0 and ps < 0.05
    paso = A and B and C
    print(f"  A {'OK' if A else 'NO'} · B {'OK' if B else 'NO'} · C {'OK' if C else 'NO'}  ->  MODELO 38 "
          f"{'APROBADO' if paso else 'NO PASA'}")

    Dc = D.dropna(subset=["pi", "pi1"] + SENAL)
    b, br = ols(X_mod(Dc), Dc["pi"].values), ols(X_ref(Dc), Dc["pi"].values)
    print(f"  Coeficientes: electricidad {b[13]:+.4f} / {b[14]:+.4f} (mes / anterior) · Brent {b[15]:+.4f} / {b[16]:+.4f}")
    ult = ppi.dropna().index[-1]
    hoy = []
    e_t = rmse(P[P.index >= CORTE], "modelo")
    print("\n=== Hoy ===")
    print(f"  Último IPRI publicado: {ult} = {ppi[ult]:.1f} ({D.loc[ult, 'pi']:+.2f} % mensual; "
          f"{ppi[ult] / ppi[ult - 12] - 1:+.1%} interanual)")
    pi_prev, nivel = D.loc[ult, "pi"], ppi[ult]
    for mes in [x for x in D.index if x > ult and np.isfinite(D.loc[x, "p"]) and np.isfinite(D.loc[x, "b"])]:
        fila = D.loc[[mes]].copy()
        fila["pi1"] = pi_prev
        nc, nr = float((X_mod(fila) @ b)[0]), float((X_ref(fila) @ br)[0])
        nivel = nivel * np.exp(nc / 100)
        ia = nivel / ppi[mes - 12] - 1
        nd = int(D.loc[mes, "dias"])
        estado = "mes completo" if nd >= mes.days_in_month - 1 else f"PARCIAL ({nd} días)"
        print(f"  {mes}: electricidad {D.loc[mes, 'el']:.0f} €/MWh ({D.loc[mes, 'p']:+.0f} %) · Brent "
              f"{D.loc[mes, 'brent_eur']:.1f} €/barril ({D.loc[mes, 'b']:+.1f} %) -> IPRI {nc:+.2f} % mensual "
              f"(sin energía {nr:+.2f}) · interanual ~{ia:+.1%} (±{e_t:.2f} pp) · {estado}")
        hoy.append(dict(mes=str(mes), nowcast_mm=nc, sin_energia_mm=nr, interanual_estimado=ia, banda=e_t,
                        electricidad_mm=float(D.loc[mes, "p"]), brent_mm=float(D.loc[mes, "b"]), estado=estado))
        pi_prev = nc
    pd.DataFrame(hoy).to_csv("alemania_precios_industriales_hoy.csv", index=False)
    return dict(P=P, D=D, ppi=ppi, hoy=hoy, b=b, ult=ult,
                res=dict(m=m, p=p, m1=mejora(P1), m2=mejora(P2), ms=ms, ps=ps, paso=paso, acierto=acierto,
                         e_m=rmse(P, "modelo"), e_r=rmse(P, "ref")))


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
    gs = fig.add_gridspec(2, 3, width_ratios=[1.45, 1, 1], hspace=0.42, wspace=0.3,
                          left=0.05, right=0.98, top=0.87, bottom=0.08)
    r = S["res"]
    fig.suptitle("AURUM · Modelo 38 · Alemania: nowcast de los precios industriales con electricidad y Brent",
                 fontsize=15, fontweight="bold", x=0.02, ha="left", y=0.975)
    fig.text(0.02, 0.925, f"Fuera de muestra desde 2008: {r['m']:+.0%} de error cuadrático frente al modelo sin energía "
             f"(Clark-West p {r['p']:.4f}) · 2008-2016 {r['m1']:+.0%} / 2017-hoy {r['m2']:+.0%} · sin 2022 {r['ms']:+.0%} · "
             f"{'APROBADO' if r['paso'] else 'NO PASA: solo contexto'}", color="#cccccc", fontsize=10)

    def tit(ax, t):
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold", color="white")
        ax.grid(color="#222222", lw=0.6)

    ax = fig.add_subplot(gs[0, 0])
    P = S["P"][S["P"].index >= pd.Period("2021-01", "M")]
    x = P.index.to_timestamp()
    ax.bar(x, P["real"], width=20, color="#555555", label="IPRI real (% mensual)")
    ax.plot(x, P["modelo"], color="#ffb000", lw=1.3, label="nowcast con energía")
    ax.plot(x, P["ref"], color="#00bfff", lw=0.8, alpha=0.7, label="sin energía")
    for h in S["hoy"]:
        ax.scatter([pd.Period(h["mes"], "M").to_timestamp()], [h["nowcast_mm"]], color="#ff4d4d", s=40, zorder=5)
    ax.axhline(0, color="#666666", lw=0.6)
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper right", ncol=3)
    tit(ax, "IPRI mensual: real y estimado fuera de muestra (punto rojo = hoy)")

    ax = fig.add_subplot(gs[1, 0])
    pp = S["ppi"]
    ia = (pp / pp.shift(12) - 1) * 100
    ia = ia[ia.index >= pd.Period("2019-01", "M")].dropna()
    ax.plot(ia.index.to_timestamp(), ia.values, color="#ffffff", lw=1.3, label="IPRI interanual (%)")
    for h in S["hoy"]:
        ax.scatter([pd.Period(h["mes"], "M").to_timestamp()], [h["interanual_estimado"] * 100], color="#ff4d4d",
                   s=40, zorder=5)
    ax.axhline(0, color="#666666", lw=0.6)
    ax2 = ax.twinx()
    D = S["D"][S["D"].index >= pd.Period("2019-01", "M")]
    ax2.plot(D.index.to_timestamp(), D["el"], color="#ffb000", lw=0.9, alpha=0.8, label="electricidad DE (€/MWh, dcha.)")
    ax2.plot(D.index.to_timestamp(), D["brent_eur"], color="#ff6b6b", lw=0.8, alpha=0.7, label="Brent (€/barril, dcha.)")
    ax2.tick_params(colors="#ffb000")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper left")
    tit(ax, "IPRI interanual y precios mayoristas de la energía")

    ax = fig.add_subplot(gs[:, 1])
    Pa = S["P"]
    ax.scatter(Pa["modelo"], Pa["real"], s=10, color="#ffb000", alpha=0.6)
    lim = max(float(Pa[["modelo", "real"]].abs().max().max()) * 1.05, 2)
    ax.plot([-lim, lim], [-lim, lim], color="#666666", ls="--", lw=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("nowcast (% mensual)")
    ax.set_ylabel("IPRI real (% mensual)")
    tit(ax, f"Nowcast frente a real · error {r['e_m']:.2f} vs {r['e_r']:.2f}")

    ax = fig.add_subplot(gs[:, 2])
    ax.axis("off")
    y = 0.98
    ax.text(0, y, f"Último IPRI publicado: {S['ult']}", fontsize=11, va="top", color="#bbbbbb")
    y -= 0.07
    for h in S["hoy"]:
        dif = h["nowcast_mm"] - h["sin_energia_mm"]
        col = "#ff4d4d" if dif >= 0.2 else "#2ecc71" if dif <= -0.2 else "#ffb000"
        ax.text(0, y, f"Nowcast {h['mes']}", fontsize=13, fontweight="bold", va="top")
        ax.text(0, y - 0.05, f"{h['nowcast_mm']:+.2f} % m/m", fontsize=24, fontweight="bold", color=col, va="top")
        ax.text(0, y - 0.13, f"interanual ~{h['interanual_estimado']:+.1%} · ±{h['banda']:.2f} pp\n"
                f"electricidad {h['electricidad_mm']:+.0f} % · Brent {h['brent_mm']:+.1f} %\n"
                f"sin energía {h['sin_energia_mm']:+.2f} · {h['estado']}",
                fontsize=9, va="top", color="#dddddd", linespacing=1.4)
        y -= 0.27
    txt = ("Cómo usarlo\n"
           "• Destatis publica el IPRI hacia el día 20 del\n  mes siguiente; la energía cotiza cada día.\n"
           "• El IPRI adelanta los precios de bienes del IPC:\n  IPRI al alza = presión para el BCE.\n"
           "• Sorpresa al alza en el IPRI = Bund a la baja\n  (rentabilidad arriba) y euro algo más firme.")
    ax.text(0, max(y, 0.34), txt, fontsize=9.2, va="top", color="#dddddd", linespacing=1.45)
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

    print("Pruebas del modelo 38")
    rng = np.random.default_rng(23)
    n = 300
    idx = pd.period_range("2000-11", periods=n, freq="M")
    pe, be = rng.normal(0, 15, n), rng.normal(0, 8, n)
    est = 0.1 * np.sin(2 * np.pi * np.arange(n) / 12)
    pi = np.zeros(n)
    for t in range(1, n):
        pi[t] = 0.1 + est[t] + 0.2 * pi[t - 1] + 0.02 * pe[t] + 0.01 * pe[t - 1] + 0.03 * be[t] + rng.normal(0, 0.3)
    ppi = pd.Series(100 * np.exp(np.cumsum(pi) / 100), index=idx)
    el = pd.Series(40 * np.exp(np.cumsum(pe) / 100), index=idx)
    brent = pd.Series(60 * np.exp(np.cumsum(be) / 100), index=idx)
    eur = pd.Series(0.9, index=idx)
    D = preparar(ppi, el, pd.Series(30, index=idx), brent, eur)
    check("variaciones de energía en EUR", np.allclose(D["p"].values, pe[2:]) and np.allclose(D["b"].values, be[2:]))
    P = oos(D, inicio=pd.Period("2008-01", "M"))
    check("señal real: mejora y Clark-West p < 0,01", mejora(P) > 0.2 and clark_west(P)[1] < 0.01, f"({mejora(P):+.1%})")
    D2 = D.copy()
    for c in ("p", "b"):
        D2[c] = rng.normal(0, 10, len(D2))
        D2[c + "1"] = D2[c].shift(1)
    P2 = oos(D2, inicio=pd.Period("2008-01", "M"))
    check("energía de ruido: no mejora", mejora(P2) < 0.03, f"({mejora(P2):+.1%})")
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
    panel(S, "alemania_precios_industriales.png", mostrar=not a.sin_ventana)
    print("\nPanel guardado: alemania_precios_industriales.png")


if __name__ == "__main__":
    main()
