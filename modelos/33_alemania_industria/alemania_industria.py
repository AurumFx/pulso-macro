"""
AURUM · Modelo 33 · Alemania: nowcast de la producción industrial con el peaje de camiones
========================================================================================
 - Cox, Triebel, Linz, Fries, Flores, Lorenz, Ollech, Dietrich, LeCrone y Webel
   (2020), "Täglicher Lkw-Maut-Fahrleistungsindex aus digitalen Prozessdaten der
   Lkw-Mauterhebung", WISTA 4/2020 (Destatis y Bundesbank).
 - Destatis (2018), "Digitale Prozessdaten aus der Lkw-Mauterhebung – neuer
   Baustein der amtlichen Konjunkturstatistiken", WISTA 6/2018.
 Idea: los camiones grandes (4 ejes o más) que pagan peaje en las autopistas
 alemanas mueven la mercancía de la industria. Sus kilómetros se conocen a los
 pocos días; la producción industrial, unas 5 semanas después de cerrar el mes.

Para qué sirve
--------------
Alemania es la economía industrial del G10 y su producción mueve el euro, el
Bund y el DAX. Este modelo estima la producción industrial del mes en cuanto
termina, un mes antes del dato oficial. Sirve para anticipar la sorpresa del
dato y para seguir en tiempo casi real si la industria alemana sale o entra en
recesión.

Datos (gratis)
--------------
 - Destatis / BALM: índice diario de kilómetros de camiones con peaje, corregido
   de calendario y estacionalidad (KSB), desde 2008. Se promedia por mes.
   (Destatis lo publica cada semana en el "Statistischer Bericht 42191".)
 - Eurostat (sts_inpr_m): producción industrial de Alemania, industria sin
   construcción (B-D), corregida de calendario y estacionalidad, desde 1991.
 Aviso: se usan las series de hoy (la producción se revisa y la corrección
 estacional del peaje se recalcula); la validación no es con datos "de la
 época", que suelen ser algo peores.

REGLAS DE APROBADO (fijadas ANTES de ver ningún resultado)
---------------------------------------------------------
 Variables en 100 x diferencia logarítmica mensual.
 Modelo:      ΔIP_t = a + ρ·ΔIP_t-1 + b0·ΔPEAJE_t + b1·ΔPEAJE_t-1
 Referencia:  ΔIP_t = a + ρ·ΔIP_t-1           (anidada: Clark-West)
 ΔIP_t-1 se conoce cuando se hace el nowcast (el dato del mes anterior sale
 antes de que acabe el mes t+1). Ventana creciente, mínimo 60 meses; fuera de
 muestra desde 2013-01.
 A. Error cuadrático medio al menos un 10 % menor que el de la referencia y
    Clark-West (Newey-West, 3 retardos) con p < 0,05.
 B. Menos error en 2013-2019 y en 2020-hoy.
 C. Quitando de la evaluación marzo-diciembre de 2020, sigue ganando con
    Clark-West p < 0,05.
 Pasa si cumple A, B y C.

Uso:
    python3 alemania_industria.py                # informe + panel (alemania_industria.png)
    python3 alemania_industria.py --test
    python3 alemania_industria.py --sin-ventana
Requisitos: pandas, numpy, matplotlib, openpyxl.  Contenido educativo, no es asesoramiento.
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
URL_MAUT = ("https://www.destatis.de/DE/Themen/Branchen-Unternehmen/Industrie-Verarbeitendes-Gewerbe/Publikationen/"
            "Downloads-Konjunktur/statistischer-bericht-lkw-maut-fahrleistungsindex-5421901.xlsx?__blob=publicationFile")
URL_IP = ("https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/sts_inpr_m?geo=DE&nace_r2=B-D"
          "&s_adj=SCA&unit=I21&indic_bt=PRD&format=JSON&lang=EN")
INICIO_OOS = pd.Period("2013-01", "M")
CORTE = pd.Period("2020-01", "M")
COVID = (pd.Period("2020-03", "M"), pd.Period("2020-12", "M"))
MIN_TRAIN = 60
DIAS_COMPLETO = 25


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


def descargar(url, nombre, timeout=180):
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
                    if os.path.exists(f):
                        print(f"  Aviso: no se pudo actualizar {nombre}; uso la copia guardada.")
                        break
                    raise
                time.sleep(15)
    return f


def cargar_peaje():
    """Índice diario KSB -> media mensual y número de días con dato."""
    d = pd.read_excel(descargar(URL_MAUT, "maut.xlsx"), sheet_name="csv-42191-b01")
    d = d[d["Saisonbereinigung"].astype(str).str.contains("KSB")].copy()
    d["Datum"] = pd.to_datetime(d["Datum"])
    d["v"] = pd.to_numeric(d["Indexwert"], errors="coerce")
    d = d.dropna(subset=["v"])
    g = d.groupby(d["Datum"].dt.to_period("M"))["v"]
    return pd.DataFrame({"peaje": g.mean(), "dias": g.size()}), d.set_index("Datum")["v"]


def cargar_ip():
    j = json.load(open(descargar(URL_IP, "eurostat_ip_de.json"), encoding="utf-8"))
    idx = j["dimension"]["time"]["category"]["index"]
    inv = {v: k for k, v in idx.items()}
    s = pd.Series({pd.Period(inv[int(k)], "M"): float(v) for k, v in j["value"].items()}).sort_index()
    return s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))


def preparar(peaje, ip):
    dip = 100 * np.log(ip).diff()
    dpe = 100 * np.log(peaje["peaje"]).diff()
    idx = dip.index.union(dpe.index)
    D = pd.DataFrame({"dip": dip.reindex(idx), "dip1": dip.reindex(idx).shift(1),
                      "dpe": dpe.reindex(idx), "dpe1": dpe.reindex(idx).shift(1)})
    D["dias"] = peaje["dias"].reindex(idx)
    return D


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def X_mod(df):
    return np.column_stack([np.ones(len(df)), df["dip1"], df["dpe"], df["dpe1"]])


def X_ref(df):
    return np.column_stack([np.ones(len(df)), df["dip1"]])


def oos(D, inicio=INICIO_OOS, min_train=MIN_TRAIN):
    D = D.dropna(subset=["dip", "dip1", "dpe", "dpe1"])
    filas = []
    for t in D.index[D.index >= inicio]:
        tr = D[D.index < t]
        if len(tr) < min_train:
            continue
        bm, br = ols(X_mod(tr), tr["dip"].values), ols(X_ref(tr), tr["dip"].values)
        h = D.loc[[t]]
        filas.append((t, h["dip"].iloc[0], float((X_mod(h) @ bm)[0]), float((X_ref(h) @ br)[0])))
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


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def informe():
    peaje, diario = cargar_peaje()
    ip = cargar_ip()
    D = preparar(peaje, ip)
    P = oos(D)
    m, (t, p) = mejora(P), clark_west(P)
    P1, P2 = P[P.index < CORTE], P[P.index >= CORTE]
    sin = P[(P.index < COVID[0]) | (P.index > COVID[1])]
    ms, (ts, ps) = mejora(sin), clark_west(sin)
    print("\n=== Modelo 33 · Alemania: producción industrial con el peaje de camiones ===")
    print(f"  Peaje diario hasta {diario.index.max().date()} · producción industrial hasta {ip.dropna().index[-1]}")
    print(f"  Meses fuera de muestra: {len(P)} ({P.index[0]} a {P.index[-1]})")
    print(f"  Error cuadrático: {m:+.1%} de mejora frente a la referencia   Clark-West t {t:.2f}, p {p:.5f}")
    print(f"  2013-2019: {mejora(P1):+.1%} · 2020-hoy: {mejora(P2):+.1%}")
    print(f"  Sin mar-dic 2020: {ms:+.1%}   Clark-West t {ts:.2f}, p {ps:.5f}")
    print(f"  Error típico sin 2020 (pp de crecimiento mensual): modelo {rmse(sin, 'modelo'):.2f} · referencia "
          f"{rmse(sin, 'ref'):.2f}")
    grandes = sin[sin["modelo"].abs() >= 0.5]
    acierto = float((np.sign(grandes["modelo"]) == np.sign(grandes["real"])).mean()) if len(grandes) else np.nan
    print(f"  Cuando espera un movimiento de 0,5 % o más ({len(grandes)} meses): acierta la dirección el {acierto:.0%}")
    A = m >= 0.10 and p < 0.05
    B = mejora(P1) > 0 and mejora(P2) > 0
    C = ms > 0 and ps < 0.05
    paso = A and B and C
    print(f"  A {'OK' if A else 'NO'} · B {'OK' if B else 'NO'} · C {'OK' if C else 'NO'}  ->  MODELO 33 "
          f"{'APROBADO' if paso else 'NO PASA'}")

    # Hoy: meses con peaje y sin producción publicada
    Dc = D.dropna(subset=["dip", "dip1", "dpe", "dpe1"])
    b = ols(X_mod(Dc), Dc["dip"].values)
    print(f"  Coeficientes: ΔIP anterior {b[1]:+.3f} · peaje del mes {b[2]:+.3f} · peaje del mes anterior {b[3]:+.3f}")
    ult_ip = ip.dropna().index[-1]
    nivel = ip[ult_ip]
    hoy = []
    print("\n=== Hoy ===")
    print(f"  Último dato oficial: {ult_ip} = {nivel:.1f} ({D.loc[ult_ip, 'dip']:+.1f} % mensual)")
    dip_prev = D.loc[ult_ip, "dip"]
    for mes in [x for x in D.index if x > ult_ip and np.isfinite(D.loc[x, "dpe"])]:
        fila = D.loc[[mes]].copy()
        fila["dip1"] = dip_prev
        nc = float((X_mod(fila) @ b)[0])
        dias = int(D.loc[mes, "dias"])
        estado = "completo" if dias >= DIAS_COMPLETO else f"PARCIAL ({dias} días)"
        nivel = nivel * np.exp(nc / 100)
        print(f"  {mes}: peaje {D.loc[mes, 'dpe']:+.1f} % mensual ({estado})  ->  producción {nc:+.1f} % "
              f"(±{rmse(sin, 'modelo'):.1f}) · índice ~{nivel:.1f}")
        hoy.append(dict(mes=str(mes), dias_peaje=dias, peaje_mm=float(D.loc[mes, "dpe"]), nowcast_ip_mm=nc,
                        banda=rmse(sin, "modelo"), indice_estimado=nivel))
        dip_prev = nc
    pd.DataFrame(hoy).to_csv("alemania_industria_hoy.csv", index=False)
    return dict(P=P, sin=sin, D=D, ip=ip, peaje=peaje, diario=diario, hoy=hoy, b=b, ult_ip=ult_ip,
                res=dict(m=m, p=p, m1=mejora(P1), m2=mejora(P2), ms=ms, ps=ps, paso=paso, acierto=acierto,
                         e_m=rmse(sin, "modelo"), e_r=rmse(sin, "ref")))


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
    fig.suptitle("AURUM · Modelo 33 · Alemania: producción industrial con el peaje de camiones",
                 fontsize=15, fontweight="bold", x=0.02, ha="left", y=0.975)
    fig.text(0.02, 0.925, f"Fuera de muestra desde 2013: {r['m']:+.0%} de error cuadrático frente a un modelo sin peaje "
             f"(Clark-West p {r['p']:.4f}) · sin 2020 {r['ms']:+.0%} (p {r['ps']:.4f}) · 2013-2019 {r['m1']:+.0%} / "
             f"2020-hoy {r['m2']:+.0%} · {'APROBADO' if r['paso'] else 'NO PASA: solo contexto'}", color="#cccccc", fontsize=10)

    def tit(ax, t):
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold", color="white")
        ax.grid(color="#222222", lw=0.6)

    ax = fig.add_subplot(gs[0, 0])
    ip, pe = S["ip"], S["peaje"]["peaje"]
    desde = pd.Period("2019-01", "M")
    a, b2 = ip[ip.index >= desde].dropna(), pe[pe.index >= desde]
    ax.plot(a.index.to_timestamp(), a / a.iloc[0] * 100, color="#ffb000", lw=1.3, label="producción industrial")
    ax.plot(b2.index.to_timestamp(), b2 / b2.iloc[0] * 100, color="#00bfff", lw=1.0, label="peaje de camiones (media mensual)")
    for h in S["hoy"]:
        m = pd.Period(h["mes"], "M")
        ax.scatter([m.to_timestamp()], [h["indice_estimado"] / a.iloc[0] * 100], color="#ff4d4d", zorder=5, s=30)
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="lower left")
    ax.set_ylabel("ene-2019 = 100")
    tit(ax, "Producción y peaje (punto rojo = nowcast)")

    ax = fig.add_subplot(gs[1, 0])
    d = S["diario"][S["diario"].index >= pd.Timestamp("2026-01-01")]
    ax.plot(d.index, d.values, color="#00bfff", lw=0.6, alpha=0.6, label="diario (corregido)")
    ax.plot(d.index, d.rolling(28).mean(), color="#ffffff", lw=1.2, label="media 28 días")
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="lower left")
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%Y"))
    tit(ax, f"Peaje diario 2026 · último {d.index.max().date()}")

    ax = fig.add_subplot(gs[:, 1])
    sin = S["sin"]
    ax.scatter(sin["modelo"], sin["real"], s=12, color="#ffb000", alpha=0.6)
    ax.plot([-6, 6], [-6, 6], color="#666666", ls="--", lw=0.8)
    ax.set_xlim(-5, 5)
    ax.set_ylim(-6, 6)
    ax.set_xlabel("nowcast (% mensual)")
    ax.set_ylabel("producción real (% mensual)")
    tit(ax, f"Nowcast frente a real (sin 2020) · error {r['e_m']:.1f} vs {r['e_r']:.1f}")

    ax = fig.add_subplot(gs[:, 2])
    ax.axis("off")
    y = 0.98
    ax.text(0, y, f"Último oficial: {S['ult_ip']}", fontsize=11, va="top", color="#bbbbbb")
    y -= 0.07
    for h in S["hoy"]:
        col = "#ff4d4d" if h["nowcast_ip_mm"] <= -0.5 else "#2ecc71" if h["nowcast_ip_mm"] >= 0.5 else "#ffb000"
        ax.text(0, y, f"Nowcast {h['mes']}", fontsize=13, fontweight="bold", va="top")
        ax.text(0, y - 0.05, f"{h['nowcast_ip_mm']:+.1f} %", fontsize=28, fontweight="bold", color=col, va="top")
        estado = "completo" if h["dias_peaje"] >= DIAS_COMPLETO else f"parcial: {h['dias_peaje']} días"
        ax.text(0, y - 0.15, f"peaje {h['peaje_mm']:+.1f} % · ±{h['banda']:.1f} pp · {estado}", fontsize=9,
                va="top", color="#dddddd")
        y -= 0.24
    txt = ("Cómo usarlo\n"
           "• El peaje sale ~5 días después de cerrar el mes;\n  la producción oficial, ~5 semanas.\n"
           "• Nowcast muy por debajo del consenso =\n  sorpresa negativa probable: euro y Bund\n"
           "  (rentabilidad) a la baja, presión al BCE.\n"
           f"• Acierta la dirección el {r['acierto']:.0%} de las veces\n  que espera un movimiento de 0,5 % o más.")
    ax.text(0, max(y, 0.42), txt, fontsize=9.2, va="top", color="#dddddd", linespacing=1.45)
    fig.text(0.02, 0.01, "Fuentes: Destatis / BALM (índice diario de peaje, KSB), Eurostat (sts_inpr_m, B-D). "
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

    print("Pruebas del modelo 33")
    rng = np.random.default_rng(11)
    n = 220
    idx = pd.period_range("2008-01", periods=n, freq="M")
    dpe = rng.normal(0, 1.5, n)
    dip = np.zeros(n)
    for t in range(1, n):
        dip[t] = -0.2 * dip[t - 1] + 0.6 * dpe[t] + 0.2 * dpe[t - 1] + rng.normal(0, 1.0)
    ip = pd.Series(100 * np.exp(np.cumsum(dip) / 100), index=idx)
    pe = pd.DataFrame({"peaje": 100 * np.exp(np.cumsum(dpe) / 100), "dias": 30}, index=idx)
    D = preparar(pe, ip)
    check("variaciones en % logarítmico", abs(D["dpe"].iloc[5] - dpe[5]) < 1e-9 and abs(D["dip"].iloc[5] - dip[5]) < 1e-9)
    P = oos(D, inicio=idx[100])
    check("señal real: mejora y Clark-West p < 0,01", mejora(P) > 0.2 and clark_west(P)[1] < 0.01, f"({mejora(P):+.1%})")
    D2 = D.copy()
    D2["dpe"] = rng.normal(0, 1.5, n)
    D2["dpe1"] = D2["dpe"].shift(1)
    P2 = oos(D2, inicio=idx[100])
    check("peaje de ruido: no mejora", mejora(P2) < 0.02, f"({mejora(P2):+.1%})")
    check("solo datos pasados", P.index.min() == idx[100] and len(P) == n - 100)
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
    panel(S, "alemania_industria.png", mostrar=not a.sin_ventana)
    print("\nPanel guardado: alemania_industria.png")


if __name__ == "__main__":
    main()
