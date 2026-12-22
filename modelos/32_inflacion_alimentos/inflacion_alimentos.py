"""
AURUM · Modelo 32 · Presión de la inflación de alimentos en el G10
=================================================================
 - Ferrucci, Jiménez-Rodríguez y Onorante (2012), "Food price pass-through in
   the euro area: non-linearities and the role of the Common Agricultural
   Policy", International Journal of Central Banking 8(1).
 - Bekkers, Brockmeier, Francois y Yang (2017), "Local food prices and
   international price transmission", World Development 96.
 Idea común: los precios mundiales de las materias primas agrícolas llegan al
 IPC de alimentos de cada país con varios meses de retraso, y lo que cuenta es
 el precio en la moneda local.

Para qué sirve
--------------
Los alimentos pesan entre el 10 % y el 20 % del IPC y son la parte de la
inflación que más nota la gente (y la que más mira un banco central cuando
teme por las expectativas). Este modelo dice cada mes cuánta inflación de
alimentos viene en los próximos 6 meses en cada país, con lo que ya ha pasado
en los mercados mundiales y en la divisa.

Datos (gratis)
--------------
 - FAO: índice de precios de los alimentos (mensual, en dólares, desde 1990).
 - BIS: tipos de cambio medios mensuales (moneda local por dólar).
 - BCE (conjunto HICP, artículo 010000 "alimentos y bebidas no alcohólicas"):
   zona euro, Alemania, Francia, Italia, España y Suecia.
 - OCDE (IPC, COICOP CP01): EE. UU., Reino Unido, Canadá, Suiza, Noruega y
   Japón (la OCDE corta algunos antes de hoy: entran en la validación con la
   historia que haya).
 Índices sin desestacionalizar: se tratan con medias por país y mes de origen.

REGLAS DE APROBADO (fijadas ANTES de ver ningún resultado)
---------------------------------------------------------
Origen t (el IPC del mes t y la FAO del mes t se conocen a mitad del mes t+1).
 Objetivo:  y_t   = ln(IPC_t+6 / IPC_t)                     (inflación de alimentos de los 6 meses siguientes)
 Inercia:   a_t   = ln(IPC_t / IPC_t-6)
 FAO local: f1_t  = ln(FAOL_t / FAOL_t-6),  f2_t = ln(FAOL_t-6 / FAOL_t-12),   FAOL = FAO x (moneda local por USD)
 Modelo:     y = media(país, mes de origen) + b·a + c1·f1 + c2·f2
 Referencia: y = media(país, mes de origen) + b·a            (anidada: Clark-West)
 Coeficientes comunes a todos los países (panel); medias por país y mes de
 origen calculadas solo con la muestra de estimación. Ventana creciente; al
 predecir en t solo se usan orígenes s <= t-6 (objetivo ya conocido).
 Predicción fuera de muestra desde 2005-01.
 A. Error cuadrático medio del panel al menos un 5 % menor que el de la
    referencia y Clark-West (media mensual del panel, Newey-West 6 retardos)
    con p < 0,05.
 B. El modelo tiene menos error en al menos 2/3 de los países con 60 meses o
    más fuera de muestra.
 C. Menos error en 2005-2014 y en 2015-hoy.
 Pasa si cumple A, B y C.

Uso:
    python3 inflacion_alimentos.py                # informe + panel (inflacion_alimentos.png)
    python3 inflacion_alimentos.py --test
    python3 inflacion_alimentos.py --sin-ventana
Requisitos: pandas, numpy, matplotlib.  Contenido educativo, no es asesoramiento.
"""

import argparse
import io
import os
import sys
import time
import urllib.request
from math import erf, sqrt

import numpy as np
import pandas as pd

CACHE = "datos_cache"
URL_FAO = ("https://www.fao.org/media/docs/worldfoodsituationlibraries/wfs-library/"
           "food_price_indices_data.csv?download=true")
URL_ECB = "https://data-api.ecb.europa.eu/service/data/HICP/M.{a}.N.010000.4D0.INX?format=csvdata"
URL_OCDE = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0/"
            "USA+GBR+CAN+CHE+NOR+JPN.M.N.CPI.IX.CP01.N.?startPeriod=1985-01&format=csvfile")
URL_BIS = "https://stats.bis.org/api/v1/data/WS_XRU/M.XM+GB+CA+CH+NO+JP+SE..A?startPeriod=1989-01&format=csv"

ECB = {"U2": "Zona euro", "DE": "Alemania", "FR": "Francia", "IT": "Italia", "ES": "España", "SE": "Suecia"}
OCDE = {"USA": "EE. UU.", "GBR": "Reino Unido", "CAN": "Canadá", "CHE": "Suiza", "NOR": "Noruega", "JPN": "Japón"}
NOMBRES = {**ECB, **OCDE}
DIVISA_BIS = {"U2": "XM", "DE": "XM", "FR": "XM", "IT": "XM", "ES": "XM", "SE": "SE",
              "GBR": "GB", "CAN": "CA", "CHE": "CH", "NOR": "NO", "JPN": "JP", "USA": None}
H = 6
INICIO_OOS = pd.Period("2005-01", "M")
MITAD = pd.Period("2015-01", "M")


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
                    raise
                time.sleep(20)
    return f


def mensual(s):
    s = s.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))


def cargar_fao():
    lineas = open(descargar(URL_FAO, "fao.csv"), encoding="utf-8-sig", errors="ignore").read().splitlines()
    i = next(k for k, l in enumerate(lineas) if l.startswith("Date"))
    d = pd.read_csv(io.StringIO("\n".join(lineas[i:])))
    d = d[d["Date"].astype(str).str.match(r"^\d{4}-\d{2}$")]
    s = pd.Series(pd.to_numeric(d["Food Price Index"], errors="coerce").values,
                  index=pd.PeriodIndex(d["Date"], freq="M"))
    return mensual(s.dropna())


def cargar_ipc():
    series = {}
    for a in ECB:
        d = pd.read_csv(descargar(URL_ECB.format(a=a), f"ecb_alimentos_{a}.csv"))
        series[a] = mensual(pd.Series(d["OBS_VALUE"].values, index=pd.PeriodIndex(d["TIME_PERIOD"], freq="M")))
    d = pd.read_csv(descargar(URL_OCDE, "ocde_alimentos.csv", 240))
    d = d[d["FREQ"] == "M"]
    for c in OCDE:
        x = d[d["REF_AREA"] == c]
        if len(x):
            series[c] = mensual(pd.Series(x["OBS_VALUE"].values, index=pd.PeriodIndex(x["TIME_PERIOD"], freq="M")))
    return series


def cargar_fx():
    d = pd.read_csv(descargar(URL_BIS, "bis_fx.csv"), usecols=["REF_AREA", "CURRENCY", "TIME_PERIOD", "OBS_VALUE"])
    p = d.pivot_table(index="TIME_PERIOD", columns="REF_AREA", values="OBS_VALUE")
    p.index = pd.PeriodIndex(p.index, freq="M")
    return p.sort_index()


# ---------------------------------------------------------------------------
# Construcción del panel
# ---------------------------------------------------------------------------
def variables(ipc, faol):
    """DataFrame mensual con y, a, f1, f2 para un país."""
    idx = ipc.index.union(faol.index)
    p, f = np.log(ipc.reindex(idx)), np.log(faol.reindex(idx))
    return pd.DataFrame({"y": p.shift(-H) - p, "a": p - p.shift(H),
                         "f1": f - f.shift(H), "f2": f.shift(H) - f.shift(2 * H)}, index=idx)


def panel(ipc, fao, fx):
    partes = []
    for c, s in ipc.items():
        cod = DIVISA_BIS[c]
        faol = fao if cod is None else (fao * fx[cod]).dropna()
        v = variables(s, faol)
        v["pais"], v["mes"] = c, v.index
        partes.append(v)
    L = pd.concat(partes, ignore_index=True)
    L["mo"] = [m.month for m in L["mes"]]
    return L


def ajustar(tr, cols):
    """Coeficientes comunes sobre datos sin la media por (país, mes de origen)."""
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


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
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
    serie = f.groupby(R["mes"]).mean().sort_index()
    t = nw_t(serie.values)
    return t, 1 - 0.5 * (1 + erf(t / sqrt(2)))


def mejora(R):
    return 1 - ((R["real"] - R["modelo"]) ** 2).mean() / ((R["real"] - R["ref"]) ** 2).mean()


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def informe():
    fao, fx, ipc = cargar_fao(), cargar_fx(), cargar_ipc()
    L = panel(ipc, fao, fx)
    R = oos(L)
    m_all = mejora(R)
    t_cw, p_cw = clark_west(R)
    print("\n=== Modelo 32 · Inflación de alimentos a 6 meses con la FAO en moneda local ===")
    print(f"  FAO hasta {fao.index[-1]} · orígenes fuera de muestra: {R['mes'].nunique()} meses, {len(R)} país-mes")
    print(f"  Error cuadrático medio: {m_all:+.1%} de mejora frente a la referencia sin FAO"
          f"   Clark-West t {t_cw:.2f}, p {p_cw:.5f}")
    filas, n_ok, n_val = [], 0, 0
    for c in NOMBRES:
        rc = R[R["pais"] == c]
        if len(rc) == 0:
            continue
        mc = mejora(rc)
        valido = len(rc) >= 60
        n_val += valido
        n_ok += valido and mc > 0
        e_m = np.sqrt(((rc["real"] - rc["modelo"]) ** 2).mean()) * 100
        e_r = np.sqrt(((rc["real"] - rc["ref"]) ** 2).mean()) * 100
        filas.append((c, mc, len(rc), e_m, e_r))
        print(f"    {NOMBRES[c]:<12} {mc:+7.1%}   ({len(rc)} meses · error típico {e_m:.2f} frente a {e_r:.2f} pp en 6 meses)")
    h1, h2 = mejora(R[R["mes"] < MITAD]), mejora(R[R["mes"] >= MITAD])
    print(f"  Mitades: 2005-2014 {h1:+.1%} · 2015-hoy {h2:+.1%}")
    A = m_all >= 0.05 and p_cw < 0.05
    B = n_ok >= 2 / 3 * n_val
    C = h1 > 0 and h2 > 0
    paso = A and B and C
    print(f"  A {'OK' if A else 'NO'} · B {'OK' if B else 'NO'} ({n_ok} de {n_val}) · C {'OK' if C else 'NO'}"
          f"  ->  MODELO 32 {'APROBADO' if paso else 'NO PASA'}")

    # Lectura de hoy: estimación con todo lo conocido
    cols = ["a", "f1", "f2"]
    Lc = L.dropna(subset=cols)
    tr = Lc[Lc["y"].notna()]
    b, med = ajustar(tr, cols)
    br, medr = ajustar(tr, ["a"])
    print(f"  Coeficientes del panel: inercia {b[0]:.3f} · FAO 0-6 meses {b[1]:.3f} · FAO 6-12 meses {b[2]:.3f}"
          f"  (traslado total {b[1] + b[2]:.3f})")
    print("\n=== Hoy: inflación de alimentos esperada en los próximos 6 meses (anualizada) ===")
    hoy = []
    limite = fao.index[-1] - 6                         # solo países con IPC reciente
    for c in NOMBRES:
        x = Lc[Lc["pais"] == c]
        if len(x) == 0 or x["mes"].max() < limite:
            continue
        u = x[x["mes"] == x["mes"].max()]
        pm = float(predecir(b, med, u, cols)[0])
        pr = float(predecir(br, medr, u, ["a"])[0])
        normal = float(np.expm1(2 * med.loc[(c, int(u["mo"].iloc[0])), "y"]))
        hoy.append(dict(pais=c, origen=str(u["mes"].iloc[0]), pasado_6m_anual=float(np.expm1(2 * u["a"].iloc[0])),
                        normal_epoca_anual=normal,
                        fao_local_6m=float(np.expm1(u["f1"].iloc[0])), esperado_6m_anual=float(np.expm1(2 * pm)),
                        sin_fao_6m_anual=float(np.expm1(2 * pr)), aporte_fao_pp=float(np.expm1(2 * pm) - np.expm1(2 * pr))))
    hoy.sort(key=lambda r: -(r["esperado_6m_anual"] - r["normal_epoca_anual"]))
    for h in hoy:
        print(f"    {NOMBRES[h['pais']]:<12} origen {h['origen']} · últimos 6 m {h['pasado_6m_anual']:+5.1%} · FAO local 6 m "
              f"{h['fao_local_6m']:+6.1%}  ->  próximos 6 m {h['esperado_6m_anual']:+5.1%} (normal en esta época "
              f"{h['normal_epoca_anual']:+.1%}; aporte FAO {h['aporte_fao_pp'] * 100:+.1f} pp)")
    pd.DataFrame(hoy).to_csv("inflacion_alimentos_hoy.csv", index=False)
    return dict(R=R, filas=filas, hoy=hoy, b=b, fao=fao, fx=fx, ipc=ipc,
                res=dict(m=m_all, p=p_cw, t=t_cw, n_ok=n_ok, n_val=n_val, h1=h1, h2=h2, paso=paso))


# ---------------------------------------------------------------------------
# Panel (fondo negro)
# ---------------------------------------------------------------------------
def panel_png(S, ruta, mostrar):
    import matplotlib
    if not mostrar:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "black", "axes.facecolor": "black", "savefig.facecolor": "black",
                         "text.color": "white", "axes.labelcolor": "white", "xtick.color": "#bbbbbb",
                         "ytick.color": "#bbbbbb", "axes.edgecolor": "#444444", "font.size": 9})
    fig = plt.figure(figsize=(15, 8.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.35, 1], hspace=0.42, wspace=0.32,
                          left=0.07, right=0.98, top=0.87, bottom=0.08)
    r = S["res"]
    fig.suptitle("AURUM · Modelo 32 · Presión de la inflación de alimentos en el G10 (FAO en moneda local)",
                 fontsize=15, fontweight="bold", x=0.02, ha="left", y=0.975)
    fig.text(0.02, 0.925, f"Fuera de muestra desde 2005: {r['m']:+.0%} de error cuadrático frente al modelo sin FAO "
             f"(Clark-West p {r['p']:.4f}) · mejora en {r['n_ok']} de {r['n_val']} países · mitades {r['h1']:+.0%} / "
             f"{r['h2']:+.0%} · {'APROBADO' if r['paso'] else 'NO PASA'}", color="#cccccc", fontsize=10)

    def tit(ax, t):
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold", color="white")
        ax.grid(color="#222222", lw=0.6)

    ax = fig.add_subplot(gs[:, 0])
    hoy = S["hoy"][::-1]
    y = np.arange(len(hoy))
    ax.barh(y + 0.2, [h["esperado_6m_anual"] * 100 for h in hoy], 0.4, color="#ffb000", label="próximos 6 meses (modelo)")
    ax.barh(y - 0.2, [h["normal_epoca_anual"] * 100 for h in hoy], 0.4, color="#555555", label="lo normal en estos meses")
    for i, h in enumerate(hoy):
        ax.text(max(h["esperado_6m_anual"], h["normal_epoca_anual"], 0) * 100 + 0.3, i,
                f"{(h['esperado_6m_anual'] - h['normal_epoca_anual']) * 100:+.1f} pp vs normal\nFAO {h['aporte_fao_pp'] * 100:+.1f} pp",
                fontsize=7.5, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels([NOMBRES[h["pais"]] for h in hoy])
    ax.axvline(0, color="#888888", lw=0.7)
    ax.set_xlabel("% anualizado (sin desestacionalizar)")
    ax.set_xlim(0, max(max(h["esperado_6m_anual"], h["normal_epoca_anual"]) for h in hoy) * 100 + 2.2)
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="lower right")
    tit(ax, "Hoy · alimentos, próximos 6 meses")

    ax = fig.add_subplot(gs[0, 1])
    fao, fx = S["fao"], S["fx"]
    f = fao[fao.index >= pd.Period("2005-01", "M")]
    x = f.index.to_timestamp()
    ax.plot(x, f.values, color="#ffb000", lw=1.2, label="FAO en dólares")
    eur = (fao * fx["XM"]).reindex(f.index)
    ax.plot(x, eur / eur.iloc[0] * f.iloc[0], color="#00bfff", lw=0.9, label="FAO en euros (mismo inicio)")
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper left")
    tit(ax, f"Índice FAO de alimentos · {fao.index[-1]}: {fao.iloc[-1]:.1f} ({fao.iloc[-1] / fao.iloc[-7] - 1:+.1%} en 6 meses)")

    ax = fig.add_subplot(gs[1, 1])
    R = S["R"]
    c = "DE" if "DE" in set(R["pais"]) else R["pais"].iloc[0]
    rc = R[R["pais"] == c].set_index("mes").sort_index()
    xx = rc.index.to_timestamp()
    ax.plot(xx, np.expm1(2 * rc["real"]) * 100, color="#888888", lw=1.0, label="real")
    ax.plot(xx, np.expm1(2 * rc["modelo"]) * 100, color="#ffb000", lw=1.0, label="modelo con FAO")
    ax.plot(xx, np.expm1(2 * rc["ref"]) * 100, color="#00bfff", lw=0.7, alpha=0.7, label="sin FAO")
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper left")
    ax.set_ylabel("% anualizado, 6 meses siguientes")
    tit(ax, f"{NOMBRES[c]}: predicción fuera de muestra y realidad")

    ax = fig.add_subplot(gs[0, 2])
    filas = sorted(S["filas"], key=lambda z: z[1])
    ax.barh([NOMBRES[z[0]] for z in filas], [z[1] * 100 for z in filas],
            color=["#2ecc71" if z[1] > 0 else "#ff4d4d" for z in filas])
    ax.axvline(0, color="#888888", lw=0.7)
    ax.set_xlabel("% menos error cuadrático que sin FAO")
    tit(ax, "Mejora por país")

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    b = S["b"]
    txt = ("Cómo usarlo\n"
           f"• Traslado: un 10 % de subida de la FAO en\n  moneda local suma ~{(b[1] + b[2]) * 10:.1f} pp a los alimentos del\n"
           "  IPC en los 6 meses siguientes (repartido en\n  el primer semestre y el segundo).\n"
           "• La divisa cuenta: un euro que se aprecia\n  frena la inflación de alimentos importada.\n"
           "• Alimentos al alza = riesgo para la inflación\n  general y para el tono de los bancos centrales\n"
           "  (sobre todo si ya están cerca de su objetivo).\n"
           "• Se actualiza cuando sale la FAO (primer\n  viernes del mes) y el IPC de cada país.")
    ax.text(0, 1, txt, va="top", fontsize=9.3, color="#dddddd", linespacing=1.45)
    fig.text(0.02, 0.01, "Fuentes: FAO, BIS, BCE (HICP), OCDE. Contenido educativo, no es asesoramiento.",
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

    print("Pruebas del modelo 32")
    idx = pd.period_range("2000-01", periods=40, freq="M")
    ipc = pd.Series(np.exp(0.01 * np.arange(40)), index=idx)
    fao = pd.Series(np.exp(0.02 * np.arange(40)), index=idx)
    v = variables(ipc, fao)
    check("objetivo = 6 meses hacia delante", abs(v["y"].iloc[10] - 0.06) < 1e-12 and np.isnan(v["y"].iloc[-1]))
    check("inercia y FAO hacia atrás", abs(v["a"].iloc[10] - 0.06) < 1e-12 and abs(v["f1"].iloc[12] - 0.12) < 1e-12
          and abs(v["f2"].iloc[12] - 0.12) < 1e-12 and np.isnan(v["f2"].iloc[11]))
    rng = np.random.default_rng(7)
    n, paises = 360, ["A", "B", "C"]
    idx = pd.period_range("1990-01", periods=n, freq="M")
    df = np.cumsum(rng.normal(0, 0.03, n))
    fao = pd.Series(np.exp(df), index=idx)

    def sim(traslado):
        ipcs = {}
        dfao = np.r_[0, np.diff(df)]
        for c in paises:
            dp = 0.002 + traslado * pd.Series(dfao).rolling(6).mean().shift(3).fillna(0).values + rng.normal(0, 0.003, n)
            dp += 0.004 * np.sin(2 * np.pi * np.arange(n) / 12)                    # estacionalidad
            ipcs[c] = pd.Series(np.exp(np.cumsum(dp)), index=idx)
        partes = []
        for c, s in ipcs.items():
            v = variables(s, fao)
            v["pais"], v["mes"] = c, v.index
            partes.append(v)
        L = pd.concat(partes, ignore_index=True)
        L["mo"] = [m.month for m in L["mes"]]
        return oos(L, inicio=pd.Period("2005-01", "M"))

    R1 = sim(1.2)
    check("con traslado: mejora y Clark-West p < 0,01", mejora(R1) > 0.1 and clark_west(R1)[1] < 0.01, f"({mejora(R1):+.1%})")
    R0 = sim(0.0)
    check("sin traslado: no mejora", mejora(R0) < 0.02, f"({mejora(R0):+.1%})")
    check("estacionalidad absorbida (sin traslado el error es pequeño)",
          np.sqrt(((R0["real"] - R0["ref"]) ** 2).mean()) < 0.015)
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
    panel_png(S, "inflacion_alimentos.png", mostrar=not a.sin_ventana)
    print("\nPanel guardado: inflacion_alimentos.png")


if __name__ == "__main__":
    main()
