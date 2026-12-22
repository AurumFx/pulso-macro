"""
AURUM · Modelo 37 · Noruega: nowcast del IPC del mes con el precio mayorista de la electricidad
===============================================================================================
 - Norges Bank (Pengepolitisk rapport 2021-2023): la electricidad, con contratos
   casi todos a precio variable, es la partida que más mueve el IPC general
   noruego de un mes a otro.
 - SSB (Estadísticas de Noruega), metodología del IPC: la electricidad se mide
   con el precio mayorista del mes más la red, y desde diciembre de 2021 se
   descuenta la subvención estatal a los hogares (strømstøtte), que cubre gran
   parte del precio por encima de un umbral. Eso puede debilitar el traslado.

Para qué sirve
--------------
SSB publica el IPC hacia el día 10 del mes siguiente. El precio mayorista de la
electricidad del sur de Noruega (zona NO2) se conoce cada día. Este modelo
traduce la electricidad del mes, en coronas noruegas, a una estimación del IPC
general antes del dato: útil para la corona noruega y para Norges Bank.

Datos (gratis, sin clave)
-------------------------
 - Energinet (Energi Data Service, api.energidataservice.dk): precio mayorista
   en EUR/MWh de la zona NO2 (sur de Noruega), horario desde 2000 hasta
   septiembre de 2025 y cada 15 minutos después.
 - BIS: tipos de cambio medios mensuales (EUR -> NOK).
 - SSB (API, tabla 14710): IPC general, índice 2025 = 100, sin desestacionalizar.

REGLAS DE APROBADO (fijadas ANTES de ver ningún resultado)
---------------------------------------------------------
 π_t = 100·Δln IPC_t (mensual, sin desestacionalizar)
 e_t = 100·Δln(media mensual de la electricidad mayorista en NOK)
 Referencia:  π_t = efecto del mes del año + ρ·π_t-1
 Modelo:      π_t = efecto del mes del año + ρ·π_t-1 + b0·e_t + b1·e_t-1   (anidado: Clark-West)
 Estimación desde 2001-01, ventana creciente, mínimo 60 meses; fuera de muestra
 desde 2008-01.
 A. Error cuadrático medio al menos un 10 % menor que el de la referencia y
    Clark-West (Newey-West, 3 retardos) con p < 0,05.
 B. Menos error en 2008-2016 y en 2017-hoy.
 C. Quitando todo 2022 (crisis energética), sigue ganando con Clark-West
    p < 0,05.
 Pasa si cumple A, B y C.
 Diagnóstico (no cuenta para aprobar): mejora antes y después de la
 subvención (diciembre de 2021).

Uso:
    python3 noruega_ipc.py                # informe + panel (suecia_ipcf.png)
    python3 noruega_ipc.py --test
    python3 noruega_ipc.py --sin-ventana
Requisitos: pandas, numpy, matplotlib.  Contenido educativo, no es asesoramiento.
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
API_EDS = "https://api.energidataservice.dk/dataset/"
TRAMOS = [  # (archivo, dataset, zona, inicio, fin, col_tiempo, col_precio, refrescar)
    ("el_NO2.json", "Elspotprices", "NO2", "2000-01-01", "2025-10-01", "HourUTC", "SpotPriceEUR", False),
    ("el_DA_NO2.json", "DayAheadPrices", "NO2", "2025-10-01", None, "TimeUTC", "DayAheadPriceEUR", True),
]
URL_SSB = "https://data.ssb.no/api/v0/en/table/14710"
CONSULTA_SSB = {"query": [{"code": "ContentsCode", "selection": {"filter": "item", "values": ["KpiIndMnd"]}}],
                "response": {"format": "json-stat2"}}
URL_BIS = "https://stats.bis.org/api/v1/data/WS_XRU/M.NO+XM..A?startPeriod=1999-01&format=csv"
SUBVENCION = pd.Period("2021-12", "M")
INICIO_EST = pd.Period("2001-01", "M")
INICIO_OOS = pd.Period("2008-01", "M")
CORTE = pd.Period("2017-01", "M")
EXTREMOS = [(pd.Period("2022-01", "M"), pd.Period("2022-12", "M"))]
MIN_TRAIN = 60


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


def _bajar(url, nombre, refrescar=True, cuerpo=None, timeout=300):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, nombre)
    if os.path.exists(f) and (not refrescar or time.time() - os.path.getmtime(f) < 86400):
        return f
    for intento in range(3):
        try:
            datos = json.dumps(cuerpo).encode() if cuerpo is not None else None
            req = urllib.request.Request(url, data=datos, headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)",
                                                                   "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout, context=_ssl()) as r:
                open(f, "wb").write(r.read())
            return f
        except Exception:
            if intento == 2:
                if os.path.exists(f):
                    print(f"  Aviso: no se pudo actualizar {nombre}; uso la copia guardada.")
                    return f
                raise
            time.sleep(10)


def cargar_electricidad():
    """Media mensual en EUR/MWh con la fuente de cada tramo, y nº de días con dato por mes."""
    partes = []
    for archivo, ds, zona, ini, fin, ct, cp, refr in TRAMOS:
        q = {"start": ini, "filter": json.dumps({"PriceArea": [zona]}), "columns": f"{ct},{cp}", "limit": 0}
        if fin:
            q["end"] = fin
        f = _bajar(API_EDS + ds + "?" + urllib.parse.urlencode(q), archivo, refrescar=refr)
        r = pd.DataFrame(json.load(open(f, encoding="utf-8"))["records"]).dropna()
        t = pd.to_datetime(r[ct]) + pd.Timedelta(hours=1)          # hora de Noruega (aprox., CET)
        s = pd.Series(r[cp].astype(float).values, index=t)
        s = s[s.index >= pd.Timestamp(ini)]
        if fin:
            s = s[s.index < pd.Timestamp(fin)]
        partes.append(s)
    h = pd.concat(partes).sort_index()
    h = h[~h.index.duplicated(keep="last")]
    per = h.index.to_period("M")
    dias = pd.Series(h.index.normalize(), index=h.index).groupby(per).nunique()
    return h.groupby(per).mean(), dias, h


def cargar_eursek():
    d = pd.read_csv(_bajar(URL_BIS, "bis_nok_eur.csv"), usecols=["REF_AREA", "TIME_PERIOD", "OBS_VALUE"])
    p = d.pivot_table(index="TIME_PERIOD", columns="REF_AREA", values="OBS_VALUE")
    p.index = pd.PeriodIndex(p.index, freq="M")
    return (p["NO"] / p["XM"]).sort_index()                     # NOK por EUR


def cargar_ipcf():
    j = json.load(open(_bajar(URL_SSB, "ssb_14710.json", cuerpo=CONSULTA_SSB), encoding="utf-8"))
    idx = j["dimension"]["Tid"]["category"]["index"]
    vals = j["value"]
    s = pd.Series({pd.Period(k.replace("M", "-"), "M"): vals[i] for k, i in idx.items() if vals[i] is not None},
                  dtype=float)
    s = s.sort_index()
    return s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))


def preparar(ipcf, el_eur, dias, eursek):
    el = (el_eur * eursek.reindex(el_eur.index).ffill()).dropna()
    idx = pd.period_range(INICIO_EST - 2, max(ipcf.index.max(), el.index.max()), freq="M")
    pi = 100 * np.log(ipcf.reindex(idx)).diff()
    e = 100 * np.log(el.reindex(idx).clip(lower=1.0)).diff()
    D = pd.DataFrame({"pi": pi, "pi1": pi.shift(1), "e": e, "e1": e.shift(1)}, index=idx)
    D["mes_año"] = [p.month for p in idx]
    D["dias"] = dias.reindex(idx)
    D["el_sek"] = el.reindex(idx)
    return D[D.index >= INICIO_EST]


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
def dummies(df):
    return np.column_stack([(df["mes_año"].values == m).astype(float) for m in range(1, 13)])


def X_ref(df):
    return np.column_stack([dummies(df), df["pi1"]])


def X_mod(df):
    return np.column_stack([dummies(df), df["pi1"], df["e"], df["e1"]])


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def oos(D, inicio=INICIO_OOS, min_train=MIN_TRAIN):
    D = D.dropna(subset=["pi", "pi1", "e", "e1"])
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
    ipcf = cargar_ipcf()
    el_eur, dias, horas = cargar_electricidad()
    eursek = cargar_eursek()
    D = preparar(ipcf, el_eur, dias, eursek)
    P = oos(D)
    m, (t, p) = mejora(P), clark_west(P)
    P1, P2 = P[P.index < CORTE], P[P.index >= CORTE]
    S = sin_extremos(P)
    ms, (ts, ps) = mejora(S), clark_west(S)
    print("\n=== Modelo 37 · Noruega: nowcast del IPC con la electricidad mayorista (NO2) ===")
    print(f"  IPC hasta {ipcf.dropna().index[-1]} · electricidad hasta {horas.index.max()} · EUR/NOK hasta "
          f"{eursek.dropna().index[-1]}")
    print(f"  Meses fuera de muestra: {len(P)} ({P.index[0]} a {P.index[-1]})")
    print(f"  Error cuadrático: {m:+.1%} de mejora frente a la referencia   Clark-West t {t:.2f}, p {p:.6f}")
    print(f"  2008-2016: {mejora(P1):+.1%} · 2017-hoy: {mejora(P2):+.1%}")
    print(f"  Sin 2022: {ms:+.1%}   Clark-West t {ts:.2f}, p {ps:.6f}")
    print(f"  Error típico (pp de inflación mensual): modelo {rmse(P, 'modelo'):.3f} · referencia {rmse(P, 'ref'):.3f}")
    grandes = P[(P["modelo"] - P["ref"]).abs() >= 0.1]
    acierto = float((np.sign(grandes["modelo"] - grandes["ref"]) == np.sign(grandes["real"] - grandes["ref"])).mean()) \
        if len(grandes) else np.nan
    print(f"  Cuando la electricidad separa el nowcast 0,1 pp o más de la referencia ({len(grandes)} meses): el dato "
          f"real cae de su lado el {acierto:.0%} de las veces")
    A = m >= 0.10 and p < 0.05
    B = mejora(P1) > 0 and mejora(P2) > 0
    C = ms > 0 and ps < 0.05
    paso = A and B and C
    print(f"  A {'OK' if A else 'NO'} · B {'OK' if B else 'NO'} · C {'OK' if C else 'NO'}  ->  MODELO 37 "
          f"{'APROBADO' if paso else 'NO PASA'}")

    antes, despues = P[P.index < SUBVENCION], P[P.index >= SUBVENCION]
    print(f"  Diagnóstico subvención: antes de dic-2021 {mejora(antes):+.1%} · desde dic-2021 {mejora(despues):+.1%}")
    Dc = D.dropna(subset=["pi", "pi1", "e", "e1"])
    b, br = ols(X_mod(Dc), Dc["pi"].values), ols(X_ref(Dc), Dc["pi"].values)
    print(f"  Coeficientes: electricidad del mes {b[13]:+.4f} · del mes anterior {b[14]:+.4f} "
          f"(un 50 % de subida = {50 * (b[13] + b[14]):+.2f} pp de IPC en dos meses)")
    ult = ipcf.dropna().index[-1]
    hoy = []
    e_t = rmse(P[P.index >= CORTE], "modelo")
    print("\n=== Hoy ===")
    print(f"  Último IPC publicado: {ult} = {ipcf[ult]:.2f} ({D.loc[ult, 'pi']:+.2f} % mensual; "
          f"{ipcf[ult] / ipcf[ult - 12] - 1:+.1%} interanual)")
    pi_prev, nivel = D.loc[ult, "pi"], ipcf[ult]
    for mes in [x for x in D.index if x > ult and np.isfinite(D.loc[x, "e"])]:
        fila = D.loc[[mes]].copy()
        fila["pi1"] = pi_prev
        nc, nr = float((X_mod(fila) @ b)[0]), float((X_ref(fila) @ br)[0])
        nivel = nivel * np.exp(nc / 100)
        ia = nivel / ipcf[mes - 12] - 1
        nd = int(D.loc[mes, "dias"])
        estado = "mes completo" if nd >= mes.days_in_month - 1 else f"PARCIAL ({nd} días de electricidad)"
        print(f"  {mes}: electricidad {D.loc[mes, 'el_sek'] / 1000:.2f} NOK/kWh ({D.loc[mes, 'e']:+.0f} %) · nowcast "
              f"IPC {nc:+.2f} % mensual (sin electricidad {nr:+.2f}) -> interanual ~{ia:+.1%} (±{e_t:.2f} pp) · {estado}")
        hoy.append(dict(mes=str(mes), nowcast_mm=nc, sin_electricidad_mm=nr, interanual_estimado=ia, banda=e_t,
                        electricidad_mm=float(D.loc[mes, "e"]), sek_kwh=float(D.loc[mes, "el_sek"] / 1000),
                        estado=estado))
        pi_prev = nc
    pd.DataFrame(hoy).to_csv("noruega_ipc_hoy.csv", index=False)
    return dict(P=P, D=D, ipcf=ipcf, hoy=hoy, b=b, ult=ult,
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
    fig.suptitle("AURUM · Modelo 37 · Noruega: nowcast del IPC con la electricidad mayorista (NO2)",
                 fontsize=15, fontweight="bold", x=0.02, ha="left", y=0.975)
    fig.text(0.02, 0.925, f"Fuera de muestra desde 2008: {r['m']:+.0%} de error cuadrático frente al modelo sin electricidad "
             f"(Clark-West p {r['p']:.4f}) · 2008-2016 {r['m1']:+.0%} / 2017-hoy {r['m2']:+.0%} · sin 2022 {r['ms']:+.0%} · "
             f"{'APROBADO' if r['paso'] else 'NO PASA: solo contexto'}", color="#cccccc", fontsize=10)

    def tit(ax, t):
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold", color="white")
        ax.grid(color="#222222", lw=0.6)

    ax = fig.add_subplot(gs[0, 0])
    P = S["P"][S["P"].index >= pd.Period("2021-01", "M")]
    x = P.index.to_timestamp()
    ax.bar(x, P["real"], width=20, color="#555555", label="IPC real (% mensual)")
    ax.plot(x, P["modelo"], color="#ffb000", lw=1.3, label="nowcast con electricidad")
    ax.plot(x, P["ref"], color="#00bfff", lw=0.8, alpha=0.7, label="sin electricidad")
    for h in S["hoy"]:
        ax.scatter([pd.Period(h["mes"], "M").to_timestamp()], [h["nowcast_mm"]], color="#ff4d4d", s=40, zorder=5)
    ax.axhline(0, color="#666666", lw=0.6)
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper right", ncol=3)
    tit(ax, "IPC mensual: real y estimado fuera de muestra (punto rojo = hoy)")

    ax = fig.add_subplot(gs[1, 0])
    ip = S["ipcf"]
    ia = (ip / ip.shift(12) - 1) * 100
    ia = ia[ia.index >= pd.Period("2019-01", "M")].dropna()
    ax.plot(ia.index.to_timestamp(), ia.values, color="#ffffff", lw=1.3, label="IPC interanual (%)")
    for h in S["hoy"]:
        ax.scatter([pd.Period(h["mes"], "M").to_timestamp()], [h["interanual_estimado"] * 100], color="#ff4d4d",
                   s=40, zorder=5)
    ax.axhline(2, color="#2ecc71", lw=0.7, ls="--")
    ax2 = ax.twinx()
    el = S["D"]["el_sek"][S["D"].index >= pd.Period("2019-01", "M")] / 1000
    ax2.plot(el.index.to_timestamp(), el.values, color="#ffb000", lw=0.9, alpha=0.8, label="electricidad NO2 (NOK/kWh, dcha.)")
    ax2.tick_params(colors="#ffb000")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper left")
    tit(ax, "IPC interanual (objetivo 2 %) y electricidad mayorista")

    ax = fig.add_subplot(gs[:, 1])
    Pa = S["P"]
    ax.scatter(Pa["modelo"], Pa["real"], s=10, color="#ffb000", alpha=0.6)
    lim = max(float(Pa[["modelo", "real"]].abs().max().max()) * 1.05, 1.5)
    ax.plot([-lim, lim], [-lim, lim], color="#666666", ls="--", lw=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("nowcast (% mensual)")
    ax.set_ylabel("IPC real (% mensual)")
    tit(ax, f"Nowcast frente a real · error {r['e_m']:.2f} vs {r['e_r']:.2f}")

    ax = fig.add_subplot(gs[:, 2])
    ax.axis("off")
    y = 0.98
    ax.text(0, y, f"Último IPC publicado: {S['ult']}", fontsize=11, va="top", color="#bbbbbb")
    y -= 0.07
    for h in S["hoy"]:
        dif = h["nowcast_mm"] - h["sin_electricidad_mm"]
        col = "#ff4d4d" if dif >= 0.1 else "#2ecc71" if dif <= -0.1 else "#ffb000"
        ax.text(0, y, f"Nowcast {h['mes']}", fontsize=13, fontweight="bold", va="top")
        ax.text(0, y - 0.05, f"{h['nowcast_mm']:+.2f} % m/m", fontsize=24, fontweight="bold", color=col, va="top")
        ax.text(0, y - 0.13, f"interanual ~{h['interanual_estimado']:+.1%} · ±{h['banda']:.2f} pp\n"
                f"electricidad {h['sek_kwh']:.2f} NOK/kWh ({h['electricidad_mm']:+.0f} %)\n"
                f"sin electricidad {h['sin_electricidad_mm']:+.2f} · {h['estado']}",
                fontsize=9, va="top", color="#dddddd", linespacing=1.4)
        y -= 0.27
    txt = ("Cómo usarlo\n"
           "• SSB publica el IPC hacia el día 10 del mes\n  siguiente; la electricidad se conoce cada día.\n"
           "• Si el nowcast se separa del consenso, hay\n  margen de sorpresa: IPC alto = corona noruega\n"
           "  al alza, Norges Bank más duro.\n"
           "• Desde dic-2021 la subvención a los hogares\n  amortigua el traslado de la electricidad.")
    ax.text(0, max(y, 0.34), txt, fontsize=9.2, va="top", color="#dddddd", linespacing=1.45)
    fig.text(0.02, 0.01, "Fuentes: SSB (tabla 14710), Energinet / Energi Data Service (Nord Pool NO2), BIS. "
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

    print("Pruebas del modelo 37")
    rng = np.random.default_rng(19)
    n = 300
    idx = pd.period_range("2000-11", periods=n, freq="M")
    e = rng.normal(0, 25, n)
    est = 0.3 * np.sin(2 * np.pi * np.arange(n) / 12)
    pi = np.zeros(n)
    for t in range(1, n):
        pi[t] = 0.15 + est[t] + 0.05 * pi[t - 1] + 0.008 * e[t] + 0.003 * e[t - 1] + rng.normal(0, 0.2)
    ipcf = pd.Series(100 * np.exp(np.cumsum(pi) / 100), index=idx)
    el = pd.Series(400 * np.exp(np.cumsum(e) / 100), index=idx)
    eursek = pd.Series(10.0, index=idx)
    D = preparar(ipcf, el / 10, pd.Series(30, index=idx), eursek)
    check("electricidad en NOK y variación logarítmica", np.allclose(D["e"].values, e[2:], atol=1e-9))
    P = oos(D, inicio=pd.Period("2008-01", "M"))
    check("señal real: mejora y Clark-West p < 0,01", mejora(P) > 0.2 and clark_west(P)[1] < 0.01, f"({mejora(P):+.1%})")
    D2 = D.copy()
    D2["e"] = rng.normal(0, 25, len(D2))
    D2["e1"] = D2["e"].shift(1)
    P2 = oos(D2, inicio=pd.Period("2008-01", "M"))
    check("electricidad de ruido: no mejora", mejora(P2) < 0.03, f"({mejora(P2):+.1%})")
    hueco = pd.Period("2010-05", "M")
    D3 = D.assign(e=np.where(D.index == hueco, np.nan, D["e"]))
    P3 = oos(D3, inicio=pd.Period("2010-01", "M"))
    check("un mes sin dato no se predice", hueco not in P3.index and len(P3) == (D.index >= pd.Period("2010-01", "M")).sum() - 1)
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
    panel(S, "noruega_ipc.png", mostrar=not a.sin_ventana)
    print("\nPanel guardado: noruega_ipc.png")


if __name__ == "__main__":
    main()
