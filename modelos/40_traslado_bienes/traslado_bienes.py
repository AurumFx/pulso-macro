"""
AURUM · Modelo 40 · Zona euro: de los precios industriales al IPC de bienes (6 meses)
====================================================================================
 - BCE (2017), "Price setting and the transmission of producer prices to consumer
   prices", Economic Bulletin 2017/2 (y su actualización de 2023): los precios
   industriales de bienes de consumo adelantan el IPC de bienes industriales sin
   energía con varios meses de retraso.
 - Modelos 38 y 39: la energía mueve los precios industriales en el mismo mes.
   Este modelo da el paso siguiente: cuánto llega al consumidor.

Para qué sirve
--------------
El IPC de bienes industriales sin energía (ropa, coches, muebles,
electrodomésticos...) es la mitad "de bienes" de la inflación subyacente que
mira el BCE. Este modelo dice cuánta inflación de bienes viene en los próximos
6 meses en cada economía, con lo que ya ha pasado en los precios industriales.

Datos (gratis)
--------------
 - BCE (conjunto HICP, artículo IGXE00): IPC armonizado de bienes industriales
   sin energía, sin desestacionalizar: zona euro (U2), Alemania, Francia, Italia,
   España y Países Bajos.
 - Eurostat (sts_inppd_m, MIG_COG): precios industriales de bienes de consumo
   en el mercado interior, índice 2021 = 100, sin desestacionalizar (Países
   Bajos solo hasta 2023: entra en la validación, no en la lectura de hoy).
 Los dos sin desestacionalizar (las rebajas de enero y julio son enormes en el
 IPC de bienes): se tratan con medias por país y mes de origen.

REGLAS DE APROBADO (fijadas ANTES de ver ningún resultado)
---------------------------------------------------------
 Origen t (el IPRI del mes t se conoce ~5 semanas después; el IPC antes).
 Objetivo:  y_t  = ln(IPCb_t+6 / IPCb_t)
 Inercia:   a_t  = ln(IPCb_t / IPCb_t-6)
 IPRI:      f1_t = ln(IPRI_t / IPRI_t-6),  f2_t = ln(IPRI_t-6 / IPRI_t-12)
 Modelo:     y = media(país, mes de origen) + b·a + c1·f1 + c2·f2
 Referencia: y = media(país, mes de origen) + b·a        (anidada: Clark-West)
 Coeficientes comunes (panel); medias solo con la muestra de estimación; al
 predecir en t solo se usan orígenes s <= t-6. Fuera de muestra desde 2006-01.
 A. Error cuadrático del panel al menos un 10 % menor que el de la referencia y
    Clark-West (media mensual del panel, Newey-West 6) p < 0,05.
 B. Menos error en al menos 4 de los 6 (con 60 meses o más fuera de muestra).
 C. Menos error en 2006-2015 y en 2016-hoy, y quitando jul-2021 a jun-2023
    (repunte de inflación) sigue con Clark-West p < 0,05.
 Pasa si cumple A, B y C.

Uso:
    python3 traslado_bienes.py                # informe + panel (traslado_bienes.png)
    python3 traslado_bienes.py --test
    python3 traslado_bienes.py --sin-ventana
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
PAISES = {"U2": ("EA20", "Zona euro"), "DE": ("DE", "Alemania"), "FR": ("FR", "Francia"), "IT": ("IT", "Italia"),
          "ES": ("ES", "España"), "NL": ("NL", "Países Bajos")}
URL_HICP = "https://data-api.ecb.europa.eu/service/data/HICP/M.{a}.N.IGXE00.4D0.INX?format=csvdata"
URL_PPI = ("https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/sts_inppd_m?geo={g}&nace_r2=MIG_COG"
           "&s_adj=NSA&unit=I21&indic_bt=PRC_PRR_DOM&format=JSON&lang=EN")
H = 6
INICIO_OOS = pd.Period("2006-01", "M")
MITAD = pd.Period("2016-01", "M")
REPUNTE = (pd.Period("2021-07", "M"), pd.Period("2023-06", "M"))
RECIENTE = pd.Period("2026-01", "M")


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


def _bajar(url, nombre, timeout=180):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, nombre)
    if os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400:
        return f
    for intento in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)"})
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


def mensual(s):
    s = s.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))


def cargar():
    ipc, ppi = {}, {}
    for a, (g, _) in PAISES.items():
        d = pd.read_csv(_bajar(URL_HICP.format(a=a), f"hicp_{a}.csv"))
        ipc[a] = mensual(pd.Series(d["OBS_VALUE"].values, index=pd.PeriodIndex(d["TIME_PERIOD"], freq="M")))
        j = json.load(open(_bajar(URL_PPI.format(g=g), f"ppic_{g}.json"), encoding="utf-8"))
        inv = {v: k for k, v in j["dimension"]["time"]["category"]["index"].items()}
        ppi[a] = mensual(pd.Series({pd.Period(inv[int(k)], "M"): float(v) for k, v in j["value"].items()}))
    return ipc, ppi


def variables(ipc, ppi):
    idx = ipc.index.union(ppi.index)
    p, f = np.log(ipc.reindex(idx)), np.log(ppi.reindex(idx))
    return pd.DataFrame({"y": p.shift(-H) - p, "a": p - p.shift(H),
                         "f1": f - f.shift(H), "f2": f.shift(H) - f.shift(2 * H)}, index=idx)


def panel_largo(ipc, ppi):
    partes = []
    for a in PAISES:
        v = variables(ipc[a], ppi[a])
        v["pais"], v["mes"] = a, v.index
        partes.append(v)
    L = pd.concat(partes, ignore_index=True)
    L["mo"] = [m.month for m in L["mes"]]
    return L


# ---------------------------------------------------------------------------
# Modelo (igual que el 32)
# ---------------------------------------------------------------------------
def ajustar(tr, cols):
    g = tr.groupby(["pais", "mo"])
    medias = g[["y"] + cols].mean()
    dm = tr[["y"] + cols] - g[["y"] + cols].transform("mean")
    b = np.linalg.lstsq(dm[cols].values, dm["y"].values, rcond=None)[0]
    return b, medias


def predecir(b, medias, hoy, cols):
    m = medias.reindex(pd.MultiIndex.from_arrays([hoy["pais"], hoy["mo"]]))
    return m["y"].values + (hoy[cols].values - m[cols].values) @ b


def oos(L, inicio=INICIO_OOS):
    cols_m, cols_r = ["a", "f1", "f2"], ["a"]
    L = L.dropna(subset=cols_m)
    res = []
    for t in sorted(m for m in L["mes"].unique() if m >= inicio):
        tr = L[(L["mes"] <= t - H) & L["y"].notna()]
        hoy = L[(L["mes"] == t) & L["y"].notna()]
        if len(hoy) == 0 or len(tr) < 240:
            continue
        bm, mm = ajustar(tr, cols_m)
        br, mr = ajustar(tr, cols_r)
        pm, pr = predecir(bm, mm, hoy, cols_m), predecir(br, mr, hoy, cols_r)
        ok = np.isfinite(pm) & np.isfinite(pr)
        res.append(pd.DataFrame({"mes": t, "pais": hoy["pais"].values[ok], "real": hoy["y"].values[ok],
                                 "modelo": pm[ok], "ref": pr[ok]}))
    return pd.concat(res, ignore_index=True)


def nw_t(x, lags=H):
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / sqrt(v / n) if v > 0 else np.nan


def clark_west(R):
    f = (R["real"] - R["ref"]) ** 2 - ((R["real"] - R["modelo"]) ** 2 - (R["ref"] - R["modelo"]) ** 2)
    t = nw_t(f.groupby(R["mes"]).mean().sort_index().values)
    return t, 1 - 0.5 * (1 + erf(t / sqrt(2)))


def mejora(R):
    return 1 - ((R["real"] - R["modelo"]) ** 2).mean() / ((R["real"] - R["ref"]) ** 2).mean()


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def informe():
    ipc, ppi = cargar()
    L = panel_largo(ipc, ppi)
    R = oos(L)
    m, (t, p) = mejora(R), clark_west(R)
    print("\n=== Modelo 40 · Zona euro: precios industriales -> IPC de bienes sin energía a 6 meses ===")
    print(f"  Orígenes fuera de muestra: {R['mes'].nunique()} meses, {len(R)} país-mes")
    print(f"  Panel: {m:+.1%} de mejora del error cuadrático frente a la referencia   Clark-West t {t:.2f}, p {p:.5f}")
    filas, n_ok, n_val = [], 0, 0
    for a, (_, nom) in PAISES.items():
        rc = R[R["pais"] == a]
        if len(rc) == 0:
            continue
        mc = mejora(rc)
        val = len(rc) >= 60
        n_val += val
        n_ok += val and mc > 0
        filas.append((a, mc, len(rc)))
        print(f"    {nom:<13} {mc:+7.1%}  ({len(rc)} meses)")
    h1, h2 = mejora(R[R["mes"] < MITAD]), mejora(R[R["mes"] >= MITAD])
    sinr = R[(R["mes"] < REPUNTE[0]) | (R["mes"] > REPUNTE[1])]
    ms, (ts, ps) = mejora(sinr), clark_west(sinr)
    print(f"  Mitades: 2006-2015 {h1:+.1%} · 2016-hoy {h2:+.1%} · sin el repunte 2021-23 {ms:+.1%} (p {ps:.5f})")
    A = m >= 0.10 and p < 0.05
    B = n_ok >= 4
    C = h1 > 0 and h2 > 0 and ms > 0 and ps < 0.05
    paso = A and B and C
    print(f"  A {'OK' if A else 'NO'} · B {'OK' if B else 'NO'} ({n_ok} de {n_val}) · C {'OK' if C else 'NO'}"
          f"  ->  MODELO 40 {'APROBADO' if paso else 'NO PASA'}")

    cols = ["a", "f1", "f2"]
    Lc = L.dropna(subset=cols)
    tr = Lc[Lc["y"].notna()]
    b, med = ajustar(tr, cols)
    br, medr = ajustar(tr, ["a"])
    print(f"  Coeficientes: inercia {b[0]:.3f} · IPRI 0-6 meses {b[1]:.3f} · IPRI 6-12 meses {b[2]:.3f}"
          f"  (traslado total {b[1] + b[2]:.3f})")
    print("\n=== Hoy: IPC de bienes sin energía en los próximos 6 meses (anualizado) ===")
    hoy = []
    for a, (_, nom) in PAISES.items():
        ult_ppi = ppi[a].dropna().index.max()
        x = Lc[Lc["pais"] == a]
        if ult_ppi < RECIENTE or len(x) == 0:
            print(f"    {nom:<13} sin IPRI reciente (último {ult_ppi}): fuera de la lectura de hoy")
            continue
        u = x[x["mes"] == x["mes"].max()]
        pm = float(predecir(b, med, u, cols)[0])
        pr = float(predecir(br, medr, u, ["a"])[0])
        normal = float(np.expm1(2 * med.loc[(a, int(u["mo"].iloc[0])), "y"]))
        h = dict(pais=a, origen=str(u["mes"].iloc[0]), ipri_6m=float(np.expm1(u["f1"].iloc[0])),
                 esperado_anual=float(np.expm1(2 * pm)), sin_ipri_anual=float(np.expm1(2 * pr)), normal_epoca=normal)
        h["aporte_ipri_pp"] = h["esperado_anual"] - h["sin_ipri_anual"]
        hoy.append(h)
        print(f"    {nom:<13} origen {h['origen']} · IPRI de consumo 6 m {h['ipri_6m']:+.1%} -> próximos 6 m "
              f"{h['esperado_anual']:+.1%} anualizado (normal en esta época {normal:+.1%}; aporte del IPRI "
              f"{h['aporte_ipri_pp'] * 100:+.1f} pp)")
    pd.DataFrame(hoy).to_csv("traslado_bienes_hoy.csv", index=False)
    return dict(R=R, filas=filas, hoy=hoy, b=b, ipc=ipc, ppi=ppi,
                res=dict(m=m, p=p, n_ok=n_ok, n_val=n_val, h1=h1, h2=h2, ms=ms, ps=ps, paso=paso))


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
    gs = fig.add_gridspec(2, 3, width_ratios=[1.2, 1.35, 1], hspace=0.42, wspace=0.32,
                          left=0.07, right=0.98, top=0.87, bottom=0.08)
    r = S["res"]
    fig.suptitle("AURUM · Modelo 40 · Zona euro: de los precios industriales al IPC de bienes (6 meses)",
                 fontsize=15, fontweight="bold", x=0.02, ha="left", y=0.975)
    fig.text(0.02, 0.925, f"Fuera de muestra desde 2006: {r['m']:+.0%} de error cuadrático frente a la inercia sola "
             f"(Clark-West p {r['p']:.4f}) · mejora en {r['n_ok']} de {r['n_val']} · mitades {r['h1']:+.0%} / {r['h2']:+.0%} · "
             f"sin el repunte 2021-23 {r['ms']:+.0%} · {'APROBADO' if r['paso'] else 'NO PASA: solo contexto'}",
             color="#cccccc", fontsize=10)

    def tit(ax, t):
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold", color="white")
        ax.grid(color="#222222", lw=0.6)

    ax = fig.add_subplot(gs[:, 0])
    hoy = S["hoy"][::-1]
    y = np.arange(len(hoy))
    ax.barh(y + 0.2, [h["esperado_anual"] * 100 for h in hoy], 0.4, color="#ffb000", label="próximos 6 meses (modelo)")
    ax.barh(y - 0.2, [h["normal_epoca"] * 100 for h in hoy], 0.4, color="#555555", label="lo normal en estos meses")
    for i, h in enumerate(hoy):
        ax.text(max(h["esperado_anual"], h["normal_epoca"], 0) * 100 + 0.1, i,
                f"{(h['esperado_anual'] - h['normal_epoca']) * 100:+.1f} pp vs normal\nIPRI {h['aporte_ipri_pp'] * 100:+.1f} pp",
                fontsize=7.5, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels([PAISES[h["pais"]][1] for h in hoy])
    ax.axvline(0, color="#888888", lw=0.7)
    lo = min(0, min(min(h["esperado_anual"], h["normal_epoca"]) for h in hoy) * 100 - 0.5)
    hi = max(max(h["esperado_anual"], h["normal_epoca"]) for h in hoy) * 100 + 2.5
    ax.set_xlim(lo, hi)
    ax.set_xlabel("% anualizado (sin desestacionalizar)")
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="lower right")
    tit(ax, "Hoy · IPC de bienes, próximos 6 meses")

    ax = fig.add_subplot(gs[0, 1])
    col = {"U2": "#ffffff", "DE": "#ffb000", "FR": "#00bfff", "IT": "#2ecc71", "ES": "#ff6b6b"}
    for a in ["U2", "DE", "FR", "IT", "ES"]:
        pp = S["ppi"][a]
        ia = (pp / pp.shift(12) - 1) * 100
        ia = ia[ia.index >= pd.Period("2019-01", "M")].dropna()
        ax.plot(ia.index.to_timestamp(), ia.values, color=col[a], lw=1.3 if a == "U2" else 0.8, label=PAISES[a][1])
    ax.axhline(0, color="#666666", lw=0.6)
    ax.legend(fontsize=7, facecolor="black", edgecolor="#444444", loc="upper left", ncol=5)
    tit(ax, "IPRI de bienes de consumo, interanual (%)")

    ax = fig.add_subplot(gs[1, 1])
    R = S["R"]
    ea = R[R["pais"] == "U2"].set_index("mes").sort_index()
    xx = ea.index.to_timestamp()
    ax.plot(xx, np.expm1(2 * ea["real"]) * 100, color="#888888", lw=1.0, label="real")
    ax.plot(xx, np.expm1(2 * ea["modelo"]) * 100, color="#ffb000", lw=1.0, label="modelo con IPRI")
    ax.plot(xx, np.expm1(2 * ea["ref"]) * 100, color="#00bfff", lw=0.7, alpha=0.7, label="solo inercia")
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper left")
    ax.set_ylabel("% anualizado, 6 meses siguientes")
    tit(ax, "Zona euro: predicción fuera de muestra y realidad")

    ax = fig.add_subplot(gs[0, 2])
    f = sorted(S["filas"], key=lambda z: z[1])
    ax.barh([PAISES[z[0]][1] for z in f], [z[1] * 100 for z in f], color=["#2ecc71" if z[1] > 0 else "#ff4d4d" for z in f])
    ax.axvline(0, color="#888888", lw=0.7)
    ax.set_xlabel("% menos error cuadrático")
    tit(ax, "Mejora por economía")

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    b = S["b"]
    txt = ("Cómo usarlo\n"
           f"• Traslado: un 10 % de subida del IPRI de\n  bienes de consumo suma ~{(b[1] + b[2]) * 10:.1f} pp al IPC\n"
           "  de bienes en 12 meses (repartido en dos\n  semestres).\n"
           "• Bienes al alza = la subyacente no baja:\n  BCE más duro, euro y rentabilidades arriba.\n"
           "• Cadena completa: energía (38-39) -> IPRI\n  -> IPC de bienes (40).")
    ax.text(0, 1, txt, va="top", fontsize=9.3, color="#dddddd", linespacing=1.45)
    fig.text(0.02, 0.01, "Fuentes: BCE (HICP IGXE00), Eurostat (sts_inppd_m MIG_COG). Contenido educativo, no es asesoramiento.",
             fontsize=7.5, color="#888888")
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

    print("Pruebas del modelo 40")
    idx = pd.period_range("2000-01", periods=40, freq="M")
    v = variables(pd.Series(np.exp(0.01 * np.arange(40)), index=idx), pd.Series(np.exp(0.02 * np.arange(40)), index=idx))
    check("objetivo 6 meses adelante e IPRI hacia atrás", abs(v["y"].iloc[10] - 0.06) < 1e-12
          and abs(v["f1"].iloc[12] - 0.12) < 1e-12 and abs(v["f2"].iloc[12] - 0.12) < 1e-12)
    rng = np.random.default_rng(31)
    n = 320
    idx = pd.period_range("1999-01", periods=n, freq="M")
    df = np.cumsum(rng.normal(0, 0.006, n))
    ppi_s = pd.Series(np.exp(df), index=idx)

    def sim(tras):
        ipc, ppi = {}, {}
        dppi = np.r_[0, np.diff(df)]
        for a in PAISES:
            dp = 0.001 + tras * pd.Series(dppi).rolling(6).mean().shift(4).fillna(0).values + rng.normal(0, 0.002, n)
            dp += 0.01 * np.where(np.isin(np.arange(n) % 12, [0, 6]), -1, 0.2)     # rebajas
            ipc[a] = pd.Series(np.exp(np.cumsum(dp)), index=idx)
            ppi[a] = ppi_s
        return oos(panel_largo(ipc, ppi))

    R1 = sim(0.8)
    check("con traslado: mejora y Clark-West p < 0,01", mejora(R1) > 0.1 and clark_west(R1)[1] < 0.01, f"({mejora(R1):+.1%})")
    R0 = sim(0.0)
    check("sin traslado: no mejora", mejora(R0) < 0.03, f"({mejora(R0):+.1%})")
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
    panel(S, "traslado_bienes.png", mostrar=not a.sin_ventana)
    print("\nPanel guardado: traslado_bienes.png")


if __name__ == "__main__":
    main()
