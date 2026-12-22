"""
AURUM · Modelo 23 · Ciclo de subastas del Tesoro de EE. UU.
===========================================================
Lou, Yan y Zhang (2013), "Anticipated and repeated shocks in liquid markets",
Review of Financial Studies 26(8).

La idea
-------
El Tesoro anuncia con dias de antelacion cuanto va a subastar. Los creadores de
mercado y los fondos tienen que hacer hueco para absorber esa oferta: venden
bonos antes de la subasta y los recompran despues. Resultado documentado: el
tipo del plazo que se subasta SUBE en los dias previos y BAJA despues.

REGLAS DE APROBADO (fijadas ANTES de ver ningun resultado)
---------------------------------------------------------
 Señal principal: subastas de notas a 10 años (nuevas y reaperturas), 1995-hoy.
 Ventana previa: cambio del tipo cupón cero a 10 años (Fed, Gürkaynak-Sack-Wright)
 del cierre de 5 sesiones antes al cierre de la sesion anterior a la subasta.
 Comparacion: todas las demas ventanas de 4 sesiones.
 A. El tipo sube mas en la ventana previa que en una ventana normal, t de Welch >= 2.
 B. Despues del paper (2013-hoy): subida media > 0 y > ventana normal.
 C. Placebo: 10.000 grupos de ventanas normales del mismo tamaño; p < 0,05.
 Pasa si cumple A, B y C.
 Informativo: la ventana posterior (sesion anterior -> 4 sesiones despues) y el
 resto de plazos (2, 3, 5, 7, 20 y 30 años).

Uso:
    python3 ciclo_subastas.py              # informe + panel (ciclo_subastas.png)
    python3 ciclo_subastas.py --test
    python3 ciclo_subastas.py --sin-ventana
Requisitos: pandas, numpy, matplotlib.  Contenido educativo, no es asesoramiento.
"""

import argparse
import io
import json
import os
import sys
import time
import urllib.request
from math import erf, sqrt

import numpy as np
import pandas as pd

CACHE = "datos_cache"
URL_GSW = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
URL_TD = "https://www.treasurydirect.gov/TA_WS/securities/search?format=json&type={tipo}&startDate={a}-01-01&endDate={a}-12-31"
PLAZOS = {2: "SVENY02", 3: "SVENY03", 5: "SVENY05", 7: "SVENY07", 10: "SVENY10", 20: "SVENY20", 30: "SVENY30"}
INICIO = pd.Timestamp("1995-01-01")
PUBLICACION = pd.Timestamp("2013-01-01")
PRE = (5, 1)          # de 5 sesiones antes a 1 sesion antes
POST = (1, -4)        # de 1 sesion antes a 4 sesiones despues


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


def cargar_curva():
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, "feds200628.csv")
    if not (os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400):
        open(f, "wb").write(_get(URL_GSW, 180))
    lineas = open(f, encoding="utf-8", errors="ignore").read().splitlines()
    i = next(k for k, l in enumerate(lineas) if l.startswith("Date"))
    d = pd.read_csv(io.StringIO("\n".join(lineas[i:])), na_values=["NA", ""], usecols=["Date"] + list(PLAZOS.values()))
    d["Date"] = pd.to_datetime(d["Date"])
    return d.set_index("Date").sort_index()


def cargar_subastas():
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, "subastas_tesoro.csv")
    if os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400:
        return pd.read_csv(f, parse_dates=["fecha"])
    filas = []
    for a in range(1994, pd.Timestamp.today().year + 1):
        for tipo in ("Note", "Bond"):
            try:
                d = json.loads(_get(URL_TD.format(tipo=tipo, a=a)))
            except Exception:
                continue
            for x in d:
                desc = (x.get("securityDescription") or "") + (x.get("type") or "")
                if "TIPS" in desc or "FRN" in desc or "Floating" in desc:
                    continue
                termino = x.get("originalSecurityTerm") or x.get("securityTerm") or ""
                try:
                    años = int(termino.split("-")[0])
                except ValueError:
                    continue
                fch = x.get("competitiveAuctionCloseDate") or x.get("auctionDate")
                if años in PLAZOS and fch:
                    filas.append({"fecha": pd.Timestamp(fch[:10]), "plazo": años,
                                  "reapertura": x.get("reopening") == "Yes"})
            time.sleep(0.2)
    s = pd.DataFrame(filas).drop_duplicates(["fecha", "plazo"]).sort_values("fecha")
    s.to_csv(f, index=False)
    return s


def ventanas(y, fechas, ini, fin):
    """Cambio del tipo (pb) del cierre de 'ini' sesiones antes al de 'fin' sesiones antes de cada fecha
    (fin negativo = sesiones despues). Devuelve (cambios en fechas de subasta, cambios en el resto)."""
    y = y.dropna()
    dias = y.index
    cambio = (y.shift(fin) - y.shift(ini)) * 100              # se apunta en la sesion de la subasta
    idx = [d for d in pd.DatetimeIndex(fechas) if d in dias]
    sub = cambio.reindex(idx).dropna()
    resto = cambio.drop(index=idx, errors="ignore").dropna()
    return sub, resto


def welch(a, b):
    t = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return t, 1 - 0.5 * (1 + erf(t / sqrt(2)))


def placebo(normal, n, real, veces=10000, semilla=5):
    rng = np.random.default_rng(semilla)
    x = normal.values
    sims = np.array([x[rng.integers(0, len(x), n)].mean() for _ in range(veces)])
    return sims, (np.sum(sims >= real) + 1) / (veces + 1)


def informe():
    print("Descargando datos (Fed y TreasuryDirect)...")
    curva = cargar_curva()
    curva = curva[curva.index >= INICIO - pd.Timedelta(days=30)]
    sub = cargar_subastas()
    sub = sub[sub["fecha"] >= INICIO]
    print(f"  Curva diaria hasta {curva.index[-1]:%Y-%m-%d} · {len(sub)} subastas de notas y bonos desde 1995")
    print("  Subastas por plazo: " + " · ".join(f"{k} años: {v}" for k, v in sub["plazo"].value_counts().sort_index().items()))

    f10 = sub.loc[sub["plazo"] == 10, "fecha"]
    pre, resto = ventanas(curva["SVENY10"], f10, *PRE)
    post, _ = ventanas(curva["SVENY10"], f10, *POST)
    resto = resto[resto.index >= INICIO]
    print("\n" + "=" * 78 + "\n NOTA A 10 AÑOS · cambio del tipo (pb) antes y despues de la subasta\n" + "=" * 78)
    filas = []
    for nombre, lo, hi in (("1995-hoy", INICIO, None), ("1995-2012", INICIO, PUBLICACION), ("2013-hoy", PUBLICACION, None)):
        sel = lambda s: s[(s.index >= lo) & ((s.index < hi) if hi is not None else True)]
        a, b, d = sel(pre), sel(resto), sel(post)
        t, _ = welch(a, b)
        filas.append({"tramo": nombre, "subastas": len(a), "antes_pb": a.mean(), "normal_pb": b.mean(),
                      "sube_antes_%": (a > 0).mean() * 100, "t_Welch": t, "despues_pb": d.mean()})
    tab = pd.DataFrame(filas).set_index("tramo")
    print("    " + tab.round(2).to_string().replace("\n", "\n    "))

    print("\n" + "=" * 78 + "\n PRUEBAS DE APROBADO (fijadas antes de ver datos)\n" + "=" * 78)
    sims, pp = placebo(resto, len(pre), pre.mean())
    A = tab.loc["1995-hoy", "antes_pb"] > tab.loc["1995-hoy", "normal_pb"] and tab.loc["1995-hoy", "t_Welch"] >= 2
    B = tab.loc["2013-hoy", "antes_pb"] > max(0, tab.loc["2013-hoy", "normal_pb"])
    C = pp < 0.05
    print(f"  A. Sube mas antes que una ventana normal, t >= 2 ... t {tab.loc['1995-hoy', 't_Welch']:.2f}   {'PASA' if A else 'FALLA'}")
    print(f"  B. Desde 2013 sube > 0 y > normal ................ {tab.loc['2013-hoy', 'antes_pb']:+.2f} pb frente a "
          f"{tab.loc['2013-hoy', 'normal_pb']:+.2f}   {'PASA' if B else 'FALLA'}")
    print(f"  C. Placebo p < 0,05 .............................. p {pp:.4f}   {'PASA' if C else 'FALLA'}")
    veredicto = "APROBADO" if (A and B and C) else "NO PASA"
    print(f"\n  VEREDICTO: {veredicto}")

    print("\n  Informativo · resto de plazos (1995-hoy, pb):")
    otros = []
    for plazo, col in PLAZOS.items():
        fs = sub.loc[sub["plazo"] == plazo, "fecha"]
        if len(fs) < 30:
            continue
        a, b = ventanas(curva[col], fs, *PRE)
        b = b[b.index >= INICIO]
        d, _ = ventanas(curva[col], fs, *POST)
        t, _ = welch(a, b)
        otros.append({"plazo": f"{plazo} años", "subastas": len(a), "antes_pb": a.mean(), "normal_pb": b.mean(),
                      "t": t, "despues_pb": d.mean()})
    otros = pd.DataFrame(otros).set_index("plazo")
    print("    " + otros.round(2).to_string().replace("\n", "\n    "))
    futuras = sub[sub["fecha"] >= pd.Timestamp.today().normalize()]
    if len(futuras):
        print("\n  Proximas subastas conocidas: " + ", ".join(f"{r.fecha:%d-%m} ({r.plazo} a)" for r in futuras.itertuples()))
    return {"pre": pre, "post": post, "resto": resto, "tab": tab, "otros": otros, "sims": sims, "pp": pp,
            "veredicto": veredicto, "curva": curva, "f10": f10}


def panel(S, ruta, mostrar):
    import matplotlib
    if not mostrar:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BG, INK, MUTE, GRID = "#000000", "#e8eaf0", "#8b93a3", "#1f2530"
    HL, UP, DN, BLU = "#ffaa28", "#22c55e", "#ef4444", "#4f8df7"
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GRID,
                         "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "text.color": INK,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    tab, pre = S["tab"], S["pre"]
    fig = plt.figure(figsize=(16, 9.4))
    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.22, left=0.05, right=0.98, top=0.88, bottom=0.07)
    col = UP if S["veredicto"] == "APROBADO" else DN
    fig.text(0.05, 0.955, "AURUM · 23 · CICLO DE SUBASTAS DEL TESORO", fontsize=19, weight="bold", color=INK)
    fig.text(0.05, 0.925, f"{S['veredicto']} · 10 años: antes {tab.loc['1995-hoy', 'antes_pb']:+.2f} pb frente a "
             f"{tab.loc['1995-hoy', 'normal_pb']:+.2f} normal (t {tab.loc['1995-hoy', 't_Welch']:.2f}) · desde 2013 "
             f"{tab.loc['2013-hoy', 'antes_pb']:+.2f} pb · placebo p {S['pp']:.3f}", fontsize=10, color=col,
             family="DejaVu Sans Mono")

    def tit(ax, t):
        ax.set_title(t, loc="left", color=INK, fontsize=11)

    ax = fig.add_subplot(gs[0, 0])
    y = S["curva"]["SVENY10"].dropna()
    dias = y.index
    perfil = []
    for k in range(-10, 11):
        cambios = []
        for d in S["f10"]:
            p = dias.searchsorted(d)
            if p < len(dias) and dias[p] == d and p - 10 >= 0 and p + k < len(dias):
                cambios.append((y.iloc[p + k] - y.iloc[p - 10]) * 100)
        perfil.append(np.mean(cambios))
    ax.plot(range(-10, 11), perfil, color=HL, lw=2, marker="o", ms=3)
    ax.axvline(0, color=DN, ls="--", lw=1)
    ax.set_xlabel("sesiones respecto a la subasta"); ax.set_ylabel("pb desde 10 sesiones antes")
    tit(ax, "Perfil medio del tipo a 10 años alrededor de la subasta")

    ax = fig.add_subplot(gs[0, 1])
    o = S["otros"]
    x = np.arange(len(o))
    ax.bar(x - 0.2, o["antes_pb"] - o["normal_pb"], 0.38, color=HL, label="antes (frente a normal)")
    ax.bar(x + 0.2, o["despues_pb"] - o["normal_pb"], 0.38, color=BLU, label="después (frente a normal)")
    ax.set_xticks(x); ax.set_xticklabels(o.index)
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylabel("pb")
    tit(ax, "Todos los plazos (1995-hoy)")

    ax = fig.add_subplot(gs[1, 0])
    años = pre.groupby(pre.index.year).mean()
    ax.bar(años.index, años.values, color=[UP if v > 0 else DN for v in años.values])
    ax.axhline(S["resto"].mean(), color=MUTE, ls="--", lw=1)
    ax.axvline(PUBLICACION.year - 0.5, color=MUTE, ls=":", lw=1)
    ax.set_ylabel("pb medio antes de la subasta")
    tit(ax, "10 años: subida previa media por año (discontinua: normal)")

    ax = fig.add_subplot(gs[1, 1])
    ax.hist(S["sims"], bins=60, color=MUTE, alpha=0.8)
    ax.axvline(pre.mean(), color=HL, lw=2, label=f"real {pre.mean():+.2f} pb")
    ax.axvline(np.percentile(S["sims"], 95), color=DN, ls="--", lw=1, label="percentil 95")
    ax.legend(frameon=False, fontsize=8)
    tit(ax, f"Placebo (p {S['pp']:.3f})")
    fig.text(0.05, 0.015, "Lou, Yan y Zhang (2013). Datos: TreasuryDirect (fechas) y Fed (curva cupón cero GSW). Contenido educativo.",
             fontsize=8, color=MUTE)
    fig.savefig(ruta, dpi=140, facecolor=BG)
    print(f"\nPanel guardado en {ruta}")
    if mostrar:
        plt.show()


def pruebas():
    ok = True

    def check(nombre, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'OK ' if cond else 'MAL'} {nombre} {extra}")

    dias = pd.bdate_range("2010-01-04", periods=300)
    y = pd.Series(np.arange(300) * 0.01, index=dias)          # sube 1 pb por sesion
    sub, resto = ventanas(y, [dias[100]], *PRE)
    check("ventana previa de 5 a 1 sesion antes = 4 pb", np.isclose(sub.iloc[0], 4.0), f"({sub.iloc[0]:.2f})")
    post, _ = ventanas(y, [dias[100]], *POST)
    check("ventana posterior de 1 antes a 4 despues = 5 pb", np.isclose(post.iloc[0], 5.0), f"({post.iloc[0]:.2f})")
    check("el dia de la subasta no esta en el grupo normal", dias[100] not in resto.index)
    sub2, _ = ventanas(y, [pd.Timestamp("2010-01-09")], *PRE)      # sabado: no es sesion
    check("una fecha sin sesion se ignora", len(sub2) == 0)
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
    S["pre"].to_csv("ciclo_subastas_10a.csv", header=["cambio_pb_antes"], index_label="fecha_subasta",
                    date_format="%Y-%m-%d")
    panel(S, "ciclo_subastas.png", not a.sin_ventana)


if __name__ == "__main__":
    main()
