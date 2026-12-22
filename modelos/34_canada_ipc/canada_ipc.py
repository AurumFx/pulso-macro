"""
AURUM · Modelo 34 · Canadá: nowcast del IPC del mes con la gasolina en dólares canadienses
=========================================================================================
 - Knotek y Zaman (2017), "Nowcasting U.S. headline and core inflation",
   Journal of Money, Credit and Banking 49(5): con los precios diarios de la
   energía se estima la inflación del mes antes del dato; la parte que no es
   energía se predice mal y la energía se predice muy bien.
 - Banco de Canadá: la gasolina explica la mayor parte de los movimientos de un
   mes a otro del IPC general canadiense.

Para qué sirve
--------------
Canadá publica el IPC unas 3 semanas después de cerrar el mes. La gasolina
mayorista cotiza cada día. Este modelo convierte la gasolina del mes (en CAD) en
una estimación del IPC general antes de que salga, algo útil para el dólar
canadiense y para las expectativas sobre el Banco de Canadá.

Datos (gratis)
--------------
 - Statistics Canada (API WDS, tabla 18-10-0004): IPC general (vector 41690973)
   e IPC sin gasolina (41693245), sin desestacionalizar.
 - EIA: gasolina convencional del puerto de Nueva York, diaria (USD/galón). Es
   la referencia mayorista del este de Norteamérica.
 - BIS: CAD por USD, media mensual.

REGLAS DE APROBADO (fijadas ANTES de ver ningún resultado)
---------------------------------------------------------
 π_t = 100·Δln IPC_t (mensual, sin desestacionalizar)
 g_t = 100·Δln (media del mes de la gasolina en CAD)
 Referencia:  π_t = efecto del mes del año + ρ·π_t-1
 Modelo:      π_t = efecto del mes del año + ρ·π_t-1 + b0·g_t + b1·g_t-1   (anidado: Clark-West)
 La gasolina del mes t se conoce al cerrar el mes; el IPC, unas 3 semanas
 después. Estimación desde 1995-01, ventana creciente, mínimo 120 meses;
 predicción fuera de muestra desde 2005-01.
 A. Error cuadrático medio al menos un 10 % menor que el de la referencia y
    Clark-West (Newey-West, 3 retardos) con p < 0,05.
 B. Menos error en 2005-2015 y en 2016-hoy.
 C. Quitando jul-2008 a jun-2009 y mar-dic 2020 (choques extremos del
    petróleo), sigue ganando con Clark-West p < 0,05.
 Pasa si cumple A, B y C.

Uso:
    python3 canada_ipc.py                # informe + panel (canada_ipc.png)
    python3 canada_ipc.py --test
    python3 canada_ipc.py --sin-ventana
Requisitos: pandas, numpy, matplotlib, xlrd.  Contenido educativo, no es asesoramiento.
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
URL_WDS = "https://www150.statcan.gc.ca/t1/wds/rest/getDataFromCubePidCoordAndLatestNPeriods"
COORD = {"ipc": "2.2.0.0.0.0.0.0.0.0", "sin_gasolina": "2.302.0.0.0.0.0.0.0.0", "gasolina_ipc": "2.184.0.0.0.0.0.0.0.0"}
URL_GAS = "https://www.eia.gov/dnav/pet/hist_xls/EER_EPMRU_PF4_Y35NY_DPGd.xls"
URL_BIS = "https://stats.bis.org/api/v1/data/WS_XRU/M.CA.CAD.A?startPeriod=1989-01&format=csv"
INICIO_EST = pd.Period("1995-01", "M")
INICIO_OOS = pd.Period("2005-01", "M")
CORTE = pd.Period("2016-01", "M")
EXTREMOS = [(pd.Period("2008-07", "M"), pd.Period("2009-06", "M")), (pd.Period("2020-03", "M"), pd.Period("2020-12", "M"))]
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


def _bajar(url, nombre, cuerpo=None, timeout=180):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, nombre)
    if os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400:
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
            time.sleep(15)


def cargar_ipc():
    cuerpo = [{"productId": 18100004, "coordinate": c, "latestN": 600} for c in COORD.values()]
    j = json.load(open(_bajar(URL_WDS, "statcan_ipc.json", cuerpo), encoding="utf-8"))
    out = {}
    por_coord = {v: k for k, v in COORD.items()}         # la API no respeta el orden de la petición
    for x in j:
        nombre = por_coord[x["object"]["coordinate"]]
        pts = x["object"]["vectorDataPoint"]
        s = pd.Series({pd.Period(p["refPer"][:7], "M"): float(p["value"]) for p in pts if p["value"] is not None})
        out[nombre] = s.sort_index()
    return pd.DataFrame(out)


def cargar_gasolina():
    d = pd.read_excel(_bajar(URL_GAS, "gasolina_nyh.xls"), sheet_name="Data 1", skiprows=2)
    d.columns = ["fecha", "usd_galon"]
    d["fecha"] = pd.to_datetime(d["fecha"])
    d = d.dropna()
    return d.set_index("fecha")["usd_galon"]


def cargar_cad():
    d = pd.read_csv(_bajar(URL_BIS, "bis_cad.csv"), usecols=["TIME_PERIOD", "OBS_VALUE"])
    return pd.Series(d["OBS_VALUE"].values, index=pd.PeriodIndex(d["TIME_PERIOD"], freq="M")).sort_index()


def preparar(ipc, gas_diaria, cad):
    per = gas_diaria.index.to_period("M")
    gm = gas_diaria.groupby(per).mean()
    dias = gas_diaria.groupby(per).size()
    gas_cad = (gm * cad.reindex(gm.index)).dropna()
    idx = pd.period_range(min(ipc.index.min(), gas_cad.index.min()), max(ipc.index.max(), gas_cad.index.max()), freq="M")
    pi = 100 * np.log(ipc["ipc"].reindex(idx)).diff()
    g = 100 * np.log(gas_cad.reindex(idx)).diff()
    D = pd.DataFrame({"pi": pi, "pi1": pi.shift(1), "g": g, "g1": g.shift(1)}, index=idx)
    D["mes_año"] = [p.month for p in idx]
    D["dias_gas"] = dias.reindex(idx)
    D["gas_cad"] = gas_cad.reindex(idx)
    return D[D.index >= INICIO_EST]


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
def dummies(df):
    return np.column_stack([(df["mes_año"].values == m).astype(float) for m in range(1, 13)])


def X_ref(df):
    return np.column_stack([dummies(df), df["pi1"]])


def X_mod(df):
    return np.column_stack([dummies(df), df["pi1"], df["g"], df["g1"]])


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def oos(D, inicio=INICIO_OOS, min_train=MIN_TRAIN):
    D = D.dropna(subset=["pi", "pi1", "g", "g1"])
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
    ipc, gas, cad = cargar_ipc(), cargar_gasolina(), cargar_cad()
    D = preparar(ipc, gas, cad)
    P = oos(D)
    m, (t, p) = mejora(P), clark_west(P)
    P1, P2 = P[P.index < CORTE], P[P.index >= CORTE]
    S = sin_extremos(P)
    ms, (ts, ps) = mejora(S), clark_west(S)
    print("\n=== Modelo 34 · Canadá: nowcast del IPC con la gasolina en CAD ===")
    print(f"  IPC hasta {ipc['ipc'].dropna().index[-1]} · gasolina diaria hasta {gas.index.max().date()} · "
          f"CAD hasta {cad.index[-1]}")
    print(f"  Meses fuera de muestra: {len(P)} ({P.index[0]} a {P.index[-1]})")
    print(f"  Error cuadrático: {m:+.1%} de mejora frente a la referencia   Clark-West t {t:.2f}, p {p:.6f}")
    print(f"  2005-2015: {mejora(P1):+.1%} · 2016-hoy: {mejora(P2):+.1%}")
    print(f"  Sin 2008-09 ni 2020: {ms:+.1%}   Clark-West t {ts:.2f}, p {ps:.6f}")
    print(f"  Error típico (pp de inflación mensual): modelo {rmse(P, 'modelo'):.3f} · referencia {rmse(P, 'ref'):.3f}")
    grandes = P[(P["modelo"] - P["ref"]).abs() >= 0.1]
    acierto = float((np.sign(grandes["modelo"] - grandes["ref"]) == np.sign(grandes["real"] - grandes["ref"])).mean())
    print(f"  Cuando la gasolina separa el nowcast 0,1 pp o más de la referencia ({len(grandes)} meses): el dato real "
          f"cae del lado del nowcast el {acierto:.0%} de las veces")
    A = m >= 0.10 and p < 0.05
    B = mejora(P1) > 0 and mejora(P2) > 0
    C = ms > 0 and ps < 0.05
    paso = A and B and C
    print(f"  A {'OK' if A else 'NO'} · B {'OK' if B else 'NO'} · C {'OK' if C else 'NO'}  ->  MODELO 34 "
          f"{'APROBADO' if paso else 'NO PASA'}")

    Dc = D.dropna(subset=["pi", "pi1", "g", "g1"])
    b, br = ols(X_mod(Dc), Dc["pi"].values), ols(X_ref(Dc), Dc["pi"].values)
    print(f"  Coeficientes: gasolina del mes {b[13]:+.4f} · gasolina del mes anterior {b[14]:+.4f} "
          f"(un 10 % de gasolina = {10 * (b[13] + b[14]):+.2f} pp de IPC en dos meses)")
    ult = ipc["ipc"].dropna().index[-1]
    hoy = []
    print("\n=== Hoy ===")
    print(f"  Último IPC publicado: {ult} = {ipc.loc[ult, 'ipc']:.1f} ({D.loc[ult, 'pi']:+.2f} % mensual; "
          f"{ipc.loc[ult, 'ipc'] / ipc.loc[ult - 12, 'ipc'] - 1:+.1%} interanual)")
    pi_prev, nivel = D.loc[ult, "pi"], ipc.loc[ult, "ipc"]
    e = rmse(P[P.index >= CORTE], "modelo")
    for mes in [x for x in D.index if x > ult and np.isfinite(D.loc[x, "g"])]:
        fila = D.loc[[mes]].copy()
        fila["pi1"] = pi_prev
        if not np.isfinite(fila["g1"].iloc[0]):
            continue
        nc, nr = float((X_mod(fila) @ b)[0]), float((X_ref(fila) @ br)[0])
        nivel = nivel * np.exp(nc / 100)
        ia = nivel / ipc.loc[mes - 12, "ipc"] - 1 if (mes - 12) in ipc.index else np.nan
        dias = int(D.loc[mes, "dias_gas"])
        estado = "mes completo" if dias >= 18 else f"PARCIAL ({dias} días de gasolina)"
        print(f"  {mes}: gasolina en CAD {D.loc[mes, 'g']:+.1f} % · nowcast IPC {nc:+.2f} % mensual "
              f"(sin gasolina {nr:+.2f}) -> interanual ~{ia:+.1%} (±{e:.2f} pp) · {estado}")
        hoy.append(dict(mes=str(mes), nowcast_mm=nc, sin_gasolina_mm=nr, interanual_estimado=ia, banda=e,
                        gasolina_cad_mm=float(D.loc[mes, "g"]), estado=estado))
        pi_prev = nc
    pd.DataFrame(hoy).to_csv("canada_ipc_hoy.csv", index=False)
    return dict(P=P, D=D, ipc=ipc, hoy=hoy, b=b, ult=ult,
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
    fig.suptitle("AURUM · Modelo 34 · Canadá: nowcast del IPC con la gasolina en dólares canadienses",
                 fontsize=15, fontweight="bold", x=0.02, ha="left", y=0.975)
    fig.text(0.02, 0.925, f"Fuera de muestra desde 2005: {r['m']:+.0%} de error cuadrático frente al modelo sin gasolina "
             f"(Clark-West p {r['p']:.4f}) · 2005-2015 {r['m1']:+.0%} / 2016-hoy {r['m2']:+.0%} · sin 2008-09 ni 2020 "
             f"{r['ms']:+.0%} · {'APROBADO' if r['paso'] else 'NO PASA'}", color="#cccccc", fontsize=10)

    def tit(ax, t):
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold", color="white")
        ax.grid(color="#222222", lw=0.6)

    ax = fig.add_subplot(gs[0, 0])
    P = S["P"][S["P"].index >= pd.Period("2021-01", "M")]
    x = P.index.to_timestamp()
    ax.bar(x, P["real"], width=20, color="#555555", label="IPC real (% mensual)")
    ax.plot(x, P["modelo"], color="#ffb000", lw=1.3, label="nowcast con gasolina")
    ax.plot(x, P["ref"], color="#00bfff", lw=0.8, alpha=0.7, label="sin gasolina")
    for h in S["hoy"]:
        ax.scatter([pd.Period(h["mes"], "M").to_timestamp()], [h["nowcast_mm"]], color="#ff4d4d", s=40, zorder=5)
    ax.axhline(0, color="#666666", lw=0.6)
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper right", ncol=3)
    tit(ax, "IPC mensual: real y estimado fuera de muestra (punto rojo = hoy)")

    ax = fig.add_subplot(gs[1, 0])
    D = S["D"]
    ia = (S["ipc"]["ipc"] / S["ipc"]["ipc"].shift(12) - 1) * 100
    ia = ia[ia.index >= pd.Period("2019-01", "M")]
    ax.plot(ia.index.to_timestamp(), ia.values, color="#ffffff", lw=1.3, label="IPC interanual (%)")
    for h in S["hoy"]:
        if np.isfinite(h["interanual_estimado"]):
            ax.scatter([pd.Period(h["mes"], "M").to_timestamp()], [h["interanual_estimado"] * 100], color="#ff4d4d",
                       s=40, zorder=5)
    ax.axhspan(1, 3, color="#2ecc71", alpha=0.08)
    ax.axhline(2, color="#2ecc71", lw=0.7, ls="--")
    ax2 = ax.twinx()
    gc = D["gas_cad"][D.index >= pd.Period("2019-01", "M")]
    ax2.plot(gc.index.to_timestamp(), gc.values, color="#ffb000", lw=0.8, alpha=0.7, label="gasolina NY en CAD/galón (dcha.)")
    ax2.tick_params(colors="#ffb000")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper right")
    tit(ax, "Inflación interanual (banda 1-3 % del Banco de Canadá)")

    ax = fig.add_subplot(gs[:, 1])
    Pa = S["P"]
    ax.scatter(Pa["modelo"], Pa["real"], s=10, color="#ffb000", alpha=0.6)
    ax.plot([-1.5, 1.5], [-1.5, 1.5], color="#666666", ls="--", lw=0.8)
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.5, 1.5)
    ax.set_xlabel("nowcast (% mensual)")
    ax.set_ylabel("IPC real (% mensual)")
    tit(ax, f"Nowcast frente a real · error {r['e_m']:.2f} vs {r['e_r']:.2f}")

    ax = fig.add_subplot(gs[:, 2])
    ax.axis("off")
    y = 0.98
    ax.text(0, y, f"Último IPC publicado: {S['ult']}", fontsize=11, va="top", color="#bbbbbb")
    y -= 0.07
    for h in S["hoy"]:
        dif = h["nowcast_mm"] - h["sin_gasolina_mm"]
        col = "#ff4d4d" if dif >= 0.1 else "#2ecc71" if dif <= -0.1 else "#ffb000"
        ax.text(0, y, f"Nowcast {h['mes']}", fontsize=13, fontweight="bold", va="top")
        ax.text(0, y - 0.05, f"{h['nowcast_mm']:+.2f} % m/m", fontsize=24, fontweight="bold", color=col, va="top")
        ax.text(0, y - 0.13, f"interanual ~{h['interanual_estimado']:+.1%} · ±{h['banda']:.2f} pp\n"
                f"gasolina en CAD {h['gasolina_cad_mm']:+.1f} % · sin gasolina {h['sin_gasolina_mm']:+.2f}\n{h['estado']}",
                fontsize=9, va="top", color="#dddddd", linespacing=1.4)
        y -= 0.29
    txt = ("Cómo usarlo\n"
           "• Statistics Canada publica el IPC ~3 semanas\n  después de cerrar el mes.\n"
           "• Si el nowcast se separa del consenso, hay\n  margen de sorpresa: IPC alto = CAD al alza y\n"
           "  Banco de Canadá menos dispuesto a bajar tipos.\n"
           f"• Cuando la gasolina mueve el nowcast 0,1 pp\n  o más, el dato cae de su lado el {r['acierto']:.0%}.")
    ax.text(0, max(y, 0.36), txt, fontsize=9.2, va="top", color="#dddddd", linespacing=1.45)
    fig.text(0.02, 0.01, "Fuentes: Statistics Canada (18-10-0004), EIA (gasolina convencional NY Harbor), BIS. "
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

    print("Pruebas del modelo 34")
    rng = np.random.default_rng(13)
    n = 380
    idx = pd.period_range("1994-01", periods=n, freq="M")
    g = rng.normal(0, 5, n)
    est = 0.2 * np.sin(2 * np.pi * np.arange(n) / 12)
    pi = np.zeros(n)
    for t in range(1, n):
        pi[t] = 0.15 + est[t] + 0.1 * pi[t - 1] + 0.035 * g[t] + 0.01 * g[t - 1] + rng.normal(0, 0.15)
    ipc = pd.DataFrame({"ipc": 100 * np.exp(np.cumsum(pi) / 100)}, index=idx)
    nivel_mes = 2 * np.exp(np.cumsum(g) / 100)
    dias = pd.date_range(idx[0].start_time, idx[-1].end_time.normalize(), freq="D")
    pos = np.array([(d.year - 1994) * 12 + d.month - 1 for d in dias])
    gas = pd.Series(nivel_mes[pos], index=dias)
    cad = pd.Series(1.3, index=idx)
    D = preparar(ipc, gas, cad)
    esperado = pd.Series(100 * np.diff(np.log(nivel_mes * 1.3)), index=idx[1:]).reindex(D.index)
    check("gasolina mensual en CAD", np.allclose(D["g"].values, esperado.values, equal_nan=True))
    P = oos(D, inicio=pd.Period("2008-01", "M"))
    check("señal real: mejora y Clark-West p < 0,01", mejora(P) > 0.2 and clark_west(P)[1] < 0.01, f"({mejora(P):+.1%})")
    D2 = D.copy()
    D2["g"] = rng.normal(0, 5, len(D2))
    D2["g1"] = D2["g"].shift(1)
    P2 = oos(D2, inicio=pd.Period("2008-01", "M"))
    check("gasolina de ruido: no mejora", mejora(P2) < 0.03, f"({mejora(P2):+.1%})")
    check("la estacionalidad la recoge la referencia", rmse(P2, "ref") < 0.27, f"({rmse(P2, 'ref'):.3f})")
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
    panel(S, "canada_ipc.png", mostrar=not a.sin_ventana)
    print("\nPanel guardado: canada_ipc.png")


if __name__ == "__main__":
    main()
