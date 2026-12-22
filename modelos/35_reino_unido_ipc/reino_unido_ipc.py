"""
AURUM · Modelo 35 · Reino Unido: nowcast del IPC del mes con el carburante del día de toma de precios
===================================================================================================
 - Knotek y Zaman (2017), "Nowcasting U.S. headline and core inflation",
   Journal of Money, Credit and Banking 49(5): la energía del mes, conocida
   antes del dato, explica buena parte de la sorpresa del IPC.
 - ONS, "Consumer Price Inflation: methods": los precios del IPC británico se
   toman en un día índice hacia mitad de mes (normalmente el segundo o tercer
   martes), no durante todo el mes.

Para qué sirve
--------------
La ONS publica el IPC unas 4-5 semanas después del día de toma de precios. El
Gobierno británico publica cada semana el precio medio en surtidor de la
gasolina y el diésel. Este modelo usa el carburante de las semanas que rodean el
día índice para estimar el IPC general del mes antes del dato: útil para la
libra, los gilts y las expectativas sobre el Banco de Inglaterra.

Datos (gratis)
--------------
 - Gobierno del Reino Unido (DESNZ), "Weekly road fuel prices": gasolina
   (ULSP) y diésel (ULSD) en surtidor, peniques por litro, cada lunes, desde
   junio de 2003.
 - ONS, serie D7BT (dataset MM23): IPC general, índice 2015 = 100, sin
   desestacionalizar.

REGLAS DE APROBADO (fijadas ANTES de ver ningún resultado)
---------------------------------------------------------
 π_t = 100·Δln IPC_t (mensual, sin desestacionalizar)
 c_t = 100·Δln(carburante de mitad de mes), donde el carburante de mitad de mes
       es la media de gasolina y diésel de los lunes del día 8 al 21 del mes.
 Referencia:  π_t = efecto del mes del año + ρ·π_t-1
 Modelo:      π_t = efecto del mes del año + ρ·π_t-1 + b0·c_t + b1·c_t-1   (anidado: Clark-West)
 Ventana creciente, mínimo 60 meses; fuera de muestra desde 2009-01.
 A. Error cuadrático medio al menos un 10 % menor que el de la referencia y
    Clark-West (Newey-West, 3 retardos) con p < 0,05.
 B. Menos error en 2009-2017 y en 2018-hoy.
 C. Quitando mar-dic 2020 y todo 2022 (choques extremos de energía), sigue
    ganando con Clark-West p < 0,05.
 Pasa si cumple A, B y C.

Uso:
    python3 reino_unido_ipc.py                # informe + panel (reino_unido_ipc.png)
    python3 reino_unido_ipc.py --test
    python3 reino_unido_ipc.py --sin-ventana
Requisitos: pandas, numpy, matplotlib.  Contenido educativo, no es asesoramiento.
"""

import argparse
import io
import os
import re
import sys
import time
import urllib.request
from math import erf, sqrt

import numpy as np
import pandas as pd

CACHE = "datos_cache"
PAGINA_FUEL = "https://www.gov.uk/government/statistics/weekly-road-fuel-prices"
URL_FUEL_HIST = ("https://assets.publishing.service.gov.uk/media/68a3326b32d2c63f869343a3/"
                 "weekly_road_fuel_prices_2003_to_2017.csv")
URL_ONS = "https://www.ons.gov.uk/generator?format=csv&uri=/economy/inflationandpriceindices/timeseries/d7bt/mm23"
INICIO_OOS = pd.Period("2009-01", "M")
CORTE = pd.Period("2018-01", "M")
EXTREMOS = [(pd.Period("2020-03", "M"), pd.Period("2020-12", "M")), (pd.Period("2022-01", "M"), pd.Period("2022-12", "M"))]
MIN_TRAIN = 60
MESES = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10,
         "NOV": 11, "DEC": 12}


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


def _get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)"})
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl()) as r:
        return r.read()


def _bajar(url, nombre, refrescar=True):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, nombre)
    if os.path.exists(f) and (not refrescar or time.time() - os.path.getmtime(f) < 86400):
        return f
    for intento in range(3):
        try:
            open(f, "wb").write(_get(url))
            return f
        except Exception:
            if intento == 2:
                if os.path.exists(f):
                    print(f"  Aviso: no se pudo actualizar {nombre}; uso la copia guardada.")
                    return f
                raise
            time.sleep(10)


def url_fuel_reciente():
    """El enlace del CSV 2018-hoy cambia cada semana: se busca en la página del Gobierno."""
    try:
        html = _get(PAGINA_FUEL).decode("utf-8", "ignore")
        m = re.search(r'https://assets\.publishing\.service\.gov\.uk/media/[^"]+/CSV__2018[^"]*\.csv', html)
        return m.group(0) if m else None
    except Exception:
        return None


def cargar_carburante():
    f1 = _bajar(URL_FUEL_HIST, "carburante_2003_2017.csv", refrescar=False)
    f2 = os.path.join(CACHE, "carburante_2018.csv")
    if not (os.path.exists(f2) and time.time() - os.path.getmtime(f2) < 86400):
        u = url_fuel_reciente()
        if u:
            f2 = _bajar(u, "carburante_2018.csv")
        elif not os.path.exists(f2):
            raise RuntimeError("No encuentro el CSV de carburante 2018-hoy en gov.uk")
    partes = []
    for f in (f1, f2):
        d = pd.read_csv(f, encoding="utf-8-sig")
        d = d.iloc[:, :3]
        d.columns = ["fecha", "gasolina", "diesel"]
        d["fecha"] = pd.to_datetime(d["fecha"], dayfirst=True, errors="coerce")
        partes.append(d.dropna())
    d = pd.concat(partes).drop_duplicates("fecha").set_index("fecha").sort_index()
    return d[["gasolina", "diesel"]].astype(float)


def cargar_ipc():
    texto = open(_bajar(URL_ONS, "ons_d7bt.csv"), encoding="utf-8-sig").read()
    d = pd.read_csv(io.StringIO(texto), header=None, names=["p", "v"])
    d = d[d["p"].astype(str).str.match(r"^\d{4} [A-Z]{3}$")]
    idx = pd.PeriodIndex([pd.Period(year=int(p[:4]), month=MESES[p[5:]], freq="M") for p in d["p"]])
    s = pd.Series(pd.to_numeric(d["v"]).values, index=idx).sort_index()
    return s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))


def mitad_de_mes(c):
    """Media de gasolina y diésel de los lunes del día 8 al 21 de cada mes."""
    x = c[(c.index.day >= 8) & (c.index.day <= 21)].mean(axis=1)
    g = x.groupby(x.index.to_period("M"))
    return g.mean(), g.size()


def preparar(ipc, carb):
    cm, n = mitad_de_mes(carb)
    idx = pd.period_range(max(ipc.index.min(), cm.index.min()), max(ipc.index.max(), cm.index.max()), freq="M")
    pi = 100 * np.log(ipc.reindex(idx)).diff()
    c = 100 * np.log(cm.reindex(idx)).diff()
    D = pd.DataFrame({"pi": pi, "pi1": pi.shift(1), "c": c, "c1": c.shift(1)}, index=idx)
    D["mes_año"] = [p.month for p in idx]
    D["lunes"] = n.reindex(idx)
    D["carb"] = cm.reindex(idx)
    return D


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
def dummies(df):
    return np.column_stack([(df["mes_año"].values == m).astype(float) for m in range(1, 13)])


def X_ref(df):
    return np.column_stack([dummies(df), df["pi1"]])


def X_mod(df):
    return np.column_stack([dummies(df), df["pi1"], df["c"], df["c1"]])


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def oos(D, inicio=INICIO_OOS, min_train=MIN_TRAIN):
    D = D.dropna(subset=["pi", "pi1", "c", "c1"])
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
    ipc, carb = cargar_ipc(), cargar_carburante()
    D = preparar(ipc, carb)
    P = oos(D)
    m, (t, p) = mejora(P), clark_west(P)
    P1, P2 = P[P.index < CORTE], P[P.index >= CORTE]
    S = sin_extremos(P)
    ms, (ts, ps) = mejora(S), clark_west(S)
    print("\n=== Modelo 35 · Reino Unido: nowcast del IPC con el carburante de mitad de mes ===")
    print(f"  IPC hasta {ipc.dropna().index[-1]} · carburante semanal hasta {carb.index.max().date()}")
    print(f"  Meses fuera de muestra: {len(P)} ({P.index[0]} a {P.index[-1]})")
    print(f"  Error cuadrático: {m:+.1%} de mejora frente a la referencia   Clark-West t {t:.2f}, p {p:.6f}")
    print(f"  2009-2017: {mejora(P1):+.1%} · 2018-hoy: {mejora(P2):+.1%}")
    print(f"  Sin 2020 ni 2022: {ms:+.1%}   Clark-West t {ts:.2f}, p {ps:.6f}")
    print(f"  Error típico (pp de inflación mensual): modelo {rmse(P, 'modelo'):.3f} · referencia {rmse(P, 'ref'):.3f}")
    grandes = P[(P["modelo"] - P["ref"]).abs() >= 0.05]
    acierto = float((np.sign(grandes["modelo"] - grandes["ref"]) == np.sign(grandes["real"] - grandes["ref"])).mean())
    print(f"  Cuando el carburante separa el nowcast 0,05 pp o más de la referencia ({len(grandes)} meses): el dato "
          f"real cae de su lado el {acierto:.0%} de las veces")
    A = m >= 0.10 and p < 0.05
    B = mejora(P1) > 0 and mejora(P2) > 0
    C = ms > 0 and ps < 0.05
    paso = A and B and C
    print(f"  A {'OK' if A else 'NO'} · B {'OK' if B else 'NO'} · C {'OK' if C else 'NO'}  ->  MODELO 35 "
          f"{'APROBADO' if paso else 'NO PASA'}")

    Dc = D.dropna(subset=["pi", "pi1", "c", "c1"])
    b, br = ols(X_mod(Dc), Dc["pi"].values), ols(X_ref(Dc), Dc["pi"].values)
    print(f"  Coeficientes: carburante del mes {b[13]:+.4f} · del mes anterior {b[14]:+.4f} "
          f"(un 10 % de carburante = {10 * (b[13] + b[14]):+.2f} pp de IPC en dos meses)")
    ult = ipc.dropna().index[-1]
    hoy = []
    e = rmse(P[P.index >= CORTE], "modelo")
    print("\n=== Hoy ===")
    print(f"  Último IPC publicado: {ult} = {ipc[ult]:.1f} ({D.loc[ult, 'pi']:+.2f} % mensual; "
          f"{ipc[ult] / ipc[ult - 12] - 1:+.1%} interanual)")
    pi_prev, nivel = D.loc[ult, "pi"], ipc[ult]
    for mes in [x for x in D.index if x > ult and np.isfinite(D.loc[x, "c"])]:
        fila = D.loc[[mes]].copy()
        fila["pi1"] = pi_prev
        nc, nr = float((X_mod(fila) @ b)[0]), float((X_ref(fila) @ br)[0])
        nivel = nivel * np.exp(nc / 100)
        ia = nivel / ipc[mes - 12] - 1
        lunes = int(D.loc[mes, "lunes"])
        estado = "completo" if lunes >= 2 else f"PARCIAL ({lunes} lunes de mitad de mes)"
        print(f"  {mes}: carburante de mitad de mes {D.loc[mes, 'c']:+.1f} % ({D.loc[mes, 'carb']:.1f} p/l) · nowcast "
              f"IPC {nc:+.2f} % mensual (sin carburante {nr:+.2f}) -> interanual ~{ia:+.1%} (±{e:.2f} pp) · {estado}")
        hoy.append(dict(mes=str(mes), nowcast_mm=nc, sin_carburante_mm=nr, interanual_estimado=ia, banda=e,
                        carburante_mm=float(D.loc[mes, "c"]), estado=estado))
        pi_prev = nc
    pd.DataFrame(hoy).to_csv("reino_unido_ipc_hoy.csv", index=False)
    return dict(P=P, D=D, ipc=ipc, carb=carb, hoy=hoy, b=b, ult=ult,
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
    fig.suptitle("AURUM · Modelo 35 · Reino Unido: nowcast del IPC con el carburante de mitad de mes",
                 fontsize=15, fontweight="bold", x=0.02, ha="left", y=0.975)
    fig.text(0.02, 0.925, f"Fuera de muestra desde 2009: {r['m']:+.0%} de error cuadrático frente al modelo sin carburante "
             f"(Clark-West p {r['p']:.4f}) · 2009-2017 {r['m1']:+.0%} / 2018-hoy {r['m2']:+.0%} · sin 2020 ni 2022 "
             f"{r['ms']:+.0%} · {'APROBADO' if r['paso'] else 'NO PASA: solo contexto'}", color="#cccccc", fontsize=10)

    def tit(ax, t):
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold", color="white")
        ax.grid(color="#222222", lw=0.6)

    ax = fig.add_subplot(gs[0, 0])
    P = S["P"][S["P"].index >= pd.Period("2021-01", "M")]
    x = P.index.to_timestamp()
    ax.bar(x, P["real"], width=20, color="#555555", label="IPC real (% mensual)")
    ax.plot(x, P["modelo"], color="#ffb000", lw=1.3, label="nowcast con carburante")
    ax.plot(x, P["ref"], color="#00bfff", lw=0.8, alpha=0.7, label="sin carburante")
    for h in S["hoy"]:
        ax.scatter([pd.Period(h["mes"], "M").to_timestamp()], [h["nowcast_mm"]], color="#ff4d4d", s=40, zorder=5)
    ax.axhline(0, color="#666666", lw=0.6)
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper right", ncol=3)
    tit(ax, "IPC mensual: real y estimado fuera de muestra (punto rojo = hoy)")

    ax = fig.add_subplot(gs[1, 0])
    ia = (S["ipc"] / S["ipc"].shift(12) - 1) * 100
    ia = ia[ia.index >= pd.Period("2019-01", "M")].dropna()
    ax.plot(ia.index.to_timestamp(), ia.values, color="#ffffff", lw=1.3, label="IPC interanual (%)")
    for h in S["hoy"]:
        ax.scatter([pd.Period(h["mes"], "M").to_timestamp()], [h["interanual_estimado"] * 100], color="#ff4d4d",
                   s=40, zorder=5)
    ax.axhline(2, color="#2ecc71", lw=0.7, ls="--")
    ax2 = ax.twinx()
    c = S["carb"][S["carb"].index >= "2019-01-01"]
    ax2.plot(c.index, c["gasolina"], color="#ffb000", lw=0.8, alpha=0.7, label="gasolina (p/l, dcha.)")
    ax2.plot(c.index, c["diesel"], color="#ff6b6b", lw=0.8, alpha=0.6, label="diésel (p/l, dcha.)")
    ax2.tick_params(colors="#ffb000")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper left")
    tit(ax, "Inflación interanual (objetivo 2 %) y carburante en surtidor")

    ax = fig.add_subplot(gs[:, 1])
    Pa = S["P"]
    ax.scatter(Pa["modelo"], Pa["real"], s=10, color="#ffb000", alpha=0.6)
    ax.plot([-1.5, 2], [-1.5, 2], color="#666666", ls="--", lw=0.8)
    ax.set_xlim(-1.0, 1.6)
    ax.set_ylim(-1.2, 2.2)
    ax.set_xlabel("nowcast (% mensual)")
    ax.set_ylabel("IPC real (% mensual)")
    tit(ax, f"Nowcast frente a real · error {r['e_m']:.2f} vs {r['e_r']:.2f}")

    ax = fig.add_subplot(gs[:, 2])
    ax.axis("off")
    y = 0.98
    ax.text(0, y, f"Último IPC publicado: {S['ult']}", fontsize=11, va="top", color="#bbbbbb")
    y -= 0.07
    for h in S["hoy"]:
        dif = h["nowcast_mm"] - h["sin_carburante_mm"]
        col = "#ff4d4d" if dif >= 0.05 else "#2ecc71" if dif <= -0.05 else "#ffb000"
        ax.text(0, y, f"Nowcast {h['mes']}", fontsize=13, fontweight="bold", va="top")
        ax.text(0, y - 0.05, f"{h['nowcast_mm']:+.2f} % m/m", fontsize=24, fontweight="bold", color=col, va="top")
        ax.text(0, y - 0.13, f"interanual ~{h['interanual_estimado']:+.1%} · ±{h['banda']:.2f} pp\n"
                f"carburante {h['carburante_mm']:+.1f} % · sin carburante {h['sin_carburante_mm']:+.2f}\n{h['estado']}",
                fontsize=9, va="top", color="#dddddd", linespacing=1.4)
        y -= 0.27
    txt = ("Cómo usarlo\n"
           "• La ONS toma los precios a mitad de mes y\n  publica el IPC ~4-5 semanas después.\n"
           "• Si el nowcast se separa del consenso, hay\n  margen de sorpresa: IPC alto = libra al alza,\n"
           "  gilts a la baja, BoE menos dispuesto a recortar.\n"
           "• La energía del hogar (tope de Ofgem) mueve\n  abril, julio, octubre y enero: el modelo no la ve.")
    ax.text(0, max(y, 0.34), txt, fontsize=9.2, va="top", color="#dddddd", linespacing=1.45)
    fig.text(0.02, 0.01, "Fuentes: ONS (D7BT, MM23), Gobierno del Reino Unido (Weekly road fuel prices). "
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

    print("Pruebas del modelo 35")
    lunes = pd.date_range("2024-01-01", "2024-03-31", freq="W-MON")
    c = pd.DataFrame({"gasolina": np.arange(len(lunes)) + 100.0, "diesel": np.arange(len(lunes)) + 110.0}, index=lunes)
    cm, n = mitad_de_mes(c)
    check("mitad de mes = lunes del 8 al 21", abs(cm[pd.Period("2024-01", "M")] - (101 + 111 + 102 + 112) / 4) < 1e-12
          and n[pd.Period("2024-01", "M")] == 2)
    rng = np.random.default_rng(17)
    nm = 280
    idx = pd.period_range("2003-06", periods=nm, freq="M")
    g = rng.normal(0, 4, nm)
    est = 0.3 * np.sin(2 * np.pi * np.arange(nm) / 12)
    pi = np.zeros(nm)
    for t in range(1, nm):
        pi[t] = 0.2 + est[t] + 0.05 * pi[t - 1] + 0.03 * g[t] + 0.01 * g[t - 1] + rng.normal(0, 0.12)
    ipc = pd.Series(100 * np.exp(np.cumsum(pi) / 100), index=idx)
    nivel = 120 * np.exp(np.cumsum(g) / 100)
    lun = pd.date_range(idx[0].start_time, idx[-1].end_time.normalize(), freq="W-MON")
    pos = np.array([(d.year - 2003) * 12 + d.month - 6 for d in lun])
    carb = pd.DataFrame({"gasolina": nivel[pos], "diesel": nivel[pos] * 1.05}, index=lun)
    D = preparar(ipc, carb)
    P = oos(D, inicio=pd.Period("2010-01", "M"))
    check("señal real: mejora y Clark-West p < 0,01", mejora(P) > 0.2 and clark_west(P)[1] < 0.01, f"({mejora(P):+.1%})")
    D2 = D.copy()
    D2["c"] = rng.normal(0, 4, len(D2))
    D2["c1"] = D2["c"].shift(1)
    P2 = oos(D2, inicio=pd.Period("2010-01", "M"))
    check("carburante de ruido: no mejora", mejora(P2) < 0.03, f"({mejora(P2):+.1%})")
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
    panel(S, "reino_unido_ipc.png", mostrar=not a.sin_ventana)
    print("\nPanel guardado: reino_unido_ipc.png")


if __name__ == "__main__":
    main()
