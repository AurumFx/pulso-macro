"""
AURUM · Modelo 25 · Nowcast del IPC en Europa (zona euro, Alemania, Francia,
Italia, España, Suecia y Reino Unido)
=========================================================================
Knotek y Zaman (2017) — el metodo que aprobo en EE. UU. (modelo 19) — llevado a
Europa. Aqui no hay gasolina semanal gratis por pais, asi que se usa el Brent
diario convertido a la moneda de cada pais (EUR, SEK, GBP).

    IPC general m/m (sin desestacionalizar) = efecto del mes del año
                                            + b · tendencia del subyacente (12 meses)
                                            + c · Brent en moneda local del mes

REGLAS DE APROBADO (fijadas ANTES de ver ningun resultado)
---------------------------------------------------------
 Fuera de muestra 2006-01 a hoy, ventana creciente desde 1999, todo lo usado
 en cada mes se conocia antes del dato. Error en la variacion mensual
 (equivale al error en la interanual, porque el mes de hace un año ya se sabe).
 Referencias: (1) el mismo modelo SIN petroleo (mes del año + subyacente) y
 (2) interanual sin cambios. Se compara con la mejor de las dos.
 A. Panel de los 7 paises: menos error que la mejor referencia y
    Diebold-Mariano p < 0,05.
 B. Menos error que la mejor referencia en al menos 5 de los 7 paises.
 C. Menos error en el panel en las dos mitades: 2006-2015 y 2016-hoy.
 Pasa si cumple A, B y C.
 Fuera por falta de datos gratis al dia: Canada, Japon, Suiza, Noruega
 (y Australia y Nueva Zelanda, que publican el IPC por trimestres).

Datos (gratis): BCE (IPC armonizado nuevo), OCDE (Reino Unido), EIA (Brent
diario) y BIS (tipos de cambio diarios).
Uso:
    python3 nowcast_ipc_g10.py               # informe + panel (nowcast_ipc_g10.png)
    python3 nowcast_ipc_g10.py --test
    python3 nowcast_ipc_g10.py --sin-ventana
Requisitos: pandas, numpy, matplotlib, xlrd.  Contenido educativo, no es asesoramiento.
"""

import argparse
import os
import sys
import time
import urllib.request
from math import erf, sqrt

import numpy as np
import pandas as pd

CACHE = "datos_cache"
ECB = "https://data-api.ecb.europa.eu/service/data/HICP/M.{area}.N.{item}.4D0.INX?format=csvdata"
OCDE_UK = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0/"
           "GBR.M.N.CPI.IX._T+_TXCP01_NRG.N.?startPeriod=1988-01&format=csvfile")
URL_BRENT = "https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls"
BIS_FX = "https://stats.bis.org/api/v1/data/WS_XRU/D.XM+SE+GB.EUR+SEK+GBP.A?format=csv&startPeriod=1998-01-01"
PAISES = {"Zona euro": ("ecb", "U2", "EUR"), "Alemania": ("ecb", "DE", "EUR"), "Francia": ("ecb", "FR", "EUR"),
          "Italia": ("ecb", "IT", "EUR"), "España": ("ecb", "ES", "EUR"), "Suecia": ("ecb", "SE", "SEK"),
          "Reino Unido": ("ocde", "GBR", "GBP")}
INICIO_DATOS = pd.Period("1999-01", "M")
INICIO_OOS = pd.Period("2006-01", "M")
MITAD = pd.Period("2016-01", "M")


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


def descargar(url, nombre, timeout=150):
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


def serie_ecb(area, item):
    d = pd.read_csv(descargar(ECB.format(area=area, item=item), f"ecb_{area}_{item}.csv"))
    return pd.Series(d["OBS_VALUE"].values, index=pd.PeriodIndex(d["TIME_PERIOD"], freq="M"), dtype=float).sort_index()


def series_uk():
    d = pd.read_csv(descargar(OCDE_UK, "ocde_uk_ipc.csv"))
    out = {}
    for exp, nombre in (("_T", "general"), ("_TXCP01_NRG", "sub")):
        x = d[d["EXPENDITURE"] == exp]
        out[nombre] = pd.Series(x["OBS_VALUE"].values, index=pd.PeriodIndex(x["TIME_PERIOD"], freq="M"), dtype=float).sort_index()
    return out["general"], out["sub"]


def brent_local():
    """Media mensual del Brent en USD, EUR, SEK y GBP (cambio diario del BIS: moneda local por USD)."""
    b = pd.read_excel(descargar(URL_BRENT, "brent_eia.xls"), sheet_name=1, skiprows=2)
    b.columns = ["fecha", "brent"]
    b = b.dropna().set_index("fecha")["brent"].astype(float)
    fx = pd.read_csv(descargar(BIS_FX, "bis_fx_diario.csv", 200), usecols=["CURRENCY", "TIME_PERIOD", "OBS_VALUE"])
    fx = fx.pivot_table(index="TIME_PERIOD", columns="CURRENCY", values="OBS_VALUE")
    fx.index = pd.to_datetime(fx.index)
    d = pd.concat([b, fx], axis=1, sort=True).ffill().dropna()
    d = d[d.index.isin(b.index)]                                  # solo dias con precio del Brent
    out = {"USD": d["brent"]}
    for m in ("EUR", "SEK", "GBP"):
        out[m] = d["brent"] * d[m]
    out = pd.DataFrame(out)
    dias = out.groupby(out.index.to_period("M")).size()
    return out.groupby(out.index.to_period("M")).mean(), dias, b.index[-1]


def cargar():
    datos = {}
    for pais, (fuente, area, mon) in PAISES.items():
        try:
            if fuente == "ecb":
                g, s = serie_ecb(area, "000000"), serie_ecb(area, "XEF000")
            else:
                g, s = series_uk()
            datos[pais] = (g, s, mon)
        except Exception as e:
            print(f"  {pais}: sin datos ({type(e).__name__})")
    oil, dias, ult_brent = brent_local()
    return datos, oil, dias, ult_brent


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
def tabla_pais(g, s, oil_m):
    pi = np.log(g).diff() * 100                                 # IPC general m/m (sin desestacionalizar)
    tend = (np.log(s) - np.log(s.shift(12))) * 100 / 12          # subyacente: media de 12 meses, % al mes
    oil = np.log(oil_m).diff() * 100                             # Brent en moneda local, media del mes
    df = pd.DataFrame({"pi": pi, "tend_prev": tend.shift(1), "oil": oil.reindex(pi.index),
                       "pi_12": pi.shift(12)})
    return df[df.index >= INICIO_DATOS]


def X(df, con_oil=True):
    dummies = np.column_stack([(df.index.month == m).astype(float) for m in range(1, 13)])
    cols = [dummies, df["tend_prev"].values[:, None]]
    if con_oil:
        cols.append(df["oil"].values[:, None])
    return np.column_stack(cols)


def ajustar(train, con_oil=True):
    return np.linalg.lstsq(X(train, con_oil), train["pi"].values, rcond=None)[0]


def oos(df):
    filas = []
    for t in df.index[(df.index >= INICIO_OOS) & df["pi"].notna()]:
        train = df.loc[: t - 1].dropna(subset=["pi", "tend_prev", "oil"])
        x = df.loc[[t]]
        if x[["tend_prev", "oil"]].isna().any(axis=None):
            continue
        filas.append({"t": t, "real": df.loc[t, "pi"],
                      "modelo": float((X(x) @ ajustar(train))[0]),
                      "sin_petroleo": float((X(x, False) @ ajustar(train, False))[0]),
                      "interanual_igual": df.loc[t, "pi_12"], "oil": df.loc[t, "oil"]})
    return pd.DataFrame(filas).set_index("t").dropna()


def dm(d, lags=3):
    d = np.asarray(d, float)
    n = len(d)
    u = d - d.mean()
    v = u @ u / n
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / n
    t = d.mean() / np.sqrt(v / n)
    return t, 1 - 0.5 * (1 + erf(t / sqrt(2)))


def rmse(R, k):
    return float(np.sqrt(((R["real"] - R[k]) ** 2).mean()))


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def informe():
    print("Descargando datos (BCE, OCDE, EIA y BIS)...")
    datos, oil, dias, ult_brent = cargar()
    print(f"  Brent diario hasta {ult_brent:%Y-%m-%d}")
    Rs, filas = {}, []
    for pais, (g, s, mon) in datos.items():
        df = tabla_pais(g, s, oil[mon])
        R = oos(df)
        Rs[pais] = (R, df, mon)
        e = {k: rmse(R, k) for k in ("modelo", "sin_petroleo", "interanual_igual")}
        mejor = min(("sin_petroleo", "interanual_igual"), key=lambda k: e[k])
        filas.append({"pais": pais, "IPC_hasta": str(g.index[-1]), "meses": len(R), "error_modelo_pp": e["modelo"],
                      "error_sin_petroleo": e["sin_petroleo"], "error_interanual_igual": e["interanual_igual"],
                      "mejora_%": (1 - e["modelo"] / e[mejor]) * 100, "gana": e["modelo"] < e[mejor]})
    tab = pd.DataFrame(filas).set_index("pais")
    print("\n" + "=" * 78 + "\n NOWCAST DEL IPC m/m · fuera de muestra (error cuadratico medio, pp)\n" + "=" * 78)
    print("    " + tab.round(3).to_string().replace("\n", "\n    "))

    todo = pd.concat({p: R for p, (R, _, _) in Rs.items()}, names=["pais", "t"])
    e_ref = {k: float(np.sqrt(((todo["real"] - todo[k]) ** 2).mean())) for k in ("sin_petroleo", "interanual_igual")}
    mejor = min(e_ref, key=e_ref.get)
    todo["d"] = (todo["real"] - todo[mejor]) ** 2 - (todo["real"] - todo["modelo"]) ** 2
    dmes = todo["d"].groupby(level="t").mean()
    t_dm, p_dm = dm(dmes.values)
    e_mod = float(np.sqrt(((todo["real"] - todo["modelo"]) ** 2).mean()))
    t_idx = todo.index.get_level_values("t")
    mit = {}
    for nombre, msk in (("2006-2015", t_idx < MITAD), ("2016-hoy", t_idx >= MITAD)):
        x = todo[msk]
        mit[nombre] = (float(np.sqrt(((x["real"] - x["modelo"]) ** 2).mean())),
                       float(np.sqrt(((x["real"] - x[mejor]) ** 2).mean())))
    print(f"\n  Panel ({len(Rs)} paises): error {e_mod:.3f} frente a {e_ref[mejor]:.3f} ({mejor.replace('_', ' ')}) · "
          f"{(1 - e_mod / e_ref[mejor]) * 100:+.0f} % · Diebold-Mariano t {t_dm:.2f}, p {p_dm:.5f}")
    for k, (a, b) in mit.items():
        print(f"    {k}: {a:.3f} frente a {b:.3f}")

    print("\n" + "=" * 78 + "\n PRUEBAS DE APROBADO (fijadas antes de ver datos)\n" + "=" * 78)
    A = e_mod < e_ref[mejor] and p_dm < 0.05
    B = int(tab["gana"].sum()) >= 5
    C = all(a < b for a, b in mit.values())
    print(f"  A. Panel con menos error y Diebold-Mariano p < 0,05 ... {'PASA' if A else 'FALLA'}")
    print(f"  B. Gana en al menos 5 de 7 paises .................... {int(tab['gana'].sum())} de {len(tab)}   {'PASA' if B else 'FALLA'}")
    print(f"  C. Gana en las dos mitades ........................... {'PASA' if C else 'FALLA'}")
    veredicto = "APROBADO" if (A and B and C) else "NO PASA"
    print(f"\n  VEREDICTO: {veredicto}")

    print("\n" + "=" * 78 + "\n HOY · nowcast de los proximos datos (IPC general m/m e interanual)\n" + "=" * 78)
    hoy = []
    for pais, (R, df, mon) in Rs.items():
        g, s = datos[pais][0], datos[pais][1]
        ult = g.index[-1]
        b = ajustar(df.dropna(subset=["pi", "tend_prev", "oil"]))
        err = rmse(R[R.index >= R.index[-1] - 59], "modelo")
        tend_ult = (np.log(s.iloc[-1]) - np.log(s.shift(12).iloc[-1])) * 100 / 12
        mes = ult + 1
        if mes in oil.index and (mes - 1) in oil.index:
            o = (np.log(oil.loc[mes, mon]) - np.log(oil.loc[mes - 1, mon])) * 100
            fila = pd.DataFrame({"tend_prev": [tend_ult], "oil": [o]}, index=pd.PeriodIndex([mes]))
            mm = float((X(fila) @ b)[0])
            yoy = ((g.iloc[-1] * np.exp(mm / 100)) / g.loc[mes - 12] - 1) * 100 if (mes - 12) in g.index else np.nan
            nota = "" if dias.get(mes, 0) >= 18 else f"Brent de solo {dias.get(mes, 0)} dias: provisional"
            hoy.append({"pais": pais, "mes": str(mes), "Brent_local_m/m_%": o, "IPC_m/m_%": mm,
                        "margen_±": 1.64 * err, "IPC_interanual_%": yoy, "nota": nota})
    hoy = pd.DataFrame(hoy).set_index("pais")
    print("    " + hoy.round(2).to_string().replace("\n", "\n    "))
    return {"tab": tab, "Rs": Rs, "veredicto": veredicto, "e_mod": e_mod, "e_ref": e_ref[mejor], "mejor": mejor,
            "p_dm": p_dm, "hoy": hoy}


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
    tab, Rs = S["tab"], S["Rs"]
    fig = plt.figure(figsize=(16, 9.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.25, left=0.07, right=0.98, top=0.88, bottom=0.07)
    col = UP if S["veredicto"] == "APROBADO" else DN
    fig.text(0.05, 0.955, "AURUM · 25 · NOWCAST DEL IPC EN EUROPA", fontsize=19, weight="bold", color=INK)
    fig.text(0.05, 0.925, f"{S['veredicto']} · panel: error {S['e_mod']:.3f} pp frente a {S['e_ref']:.3f} "
             f"({S['mejor'].replace('_', ' ')}) · {(1 - S['e_mod'] / S['e_ref']) * 100:.0f} % menos · p {S['p_dm']:.4f} · "
             f"gana en {int(tab['gana'].sum())} de {len(tab)}", fontsize=10, color=col, family="DejaVu Sans Mono")

    def tit(ax, t):
        ax.set_title(t, loc="left", color=INK, fontsize=11)

    ax = fig.add_subplot(gs[0, 0])
    t = tab.sort_values("mejora_%")
    ax.barh(t.index, t["mejora_%"], color=[UP if v > 0 else DN for v in t["mejora_%"]])
    ax.axvline(0, color=MUTE, lw=0.6)
    ax.set_xlabel("% menos error que la mejor referencia")
    tit(ax, "Mejora país a país (fuera de muestra desde 2006)")

    ax = fig.add_subplot(gs[0, 1])
    R = Rs["Zona euro"][0] if "Zona euro" in Rs else list(Rs.values())[0][0]
    x = R[R.index >= R.index[-1] - 71]
    ts = x.index.to_timestamp()
    ax.bar(ts, x["real"], width=20, color=MUTE, alpha=0.7, label="IPC real m/m")
    ax.plot(ts, x["modelo"], color=HL, lw=1.5, marker="o", ms=3, label="nowcast")
    ax.plot(ts, x["sin_petroleo"], color=BLU, lw=0.9, ls="--", label="sin petróleo")
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.legend(frameon=False, fontsize=8, ncol=3)
    tit(ax, "Zona euro: últimos 6 años")

    ax = fig.add_subplot(gs[1, 0])
    for (pais, (R, _, _)), c in zip(Rs.items(), [HL, PUR, BLU, UP, DN, INK, MUTE]):
        cum = ((R["real"] - R["sin_petroleo"]) ** 2 - (R["real"] - R["modelo"]) ** 2).cumsum()
        ax.plot(cum.index.to_timestamp(), cum, color=c, lw=1.2, label=pais)
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    tit(ax, "Ventaja acumulada frente al modelo sin petróleo (sube = mejor)")

    ax = fig.add_subplot(gs[1, 1])
    h = S["hoy"]
    if len(h):
        y = np.arange(len(h))
        ax.barh(y, h["IPC_m/m_%"], xerr=h["margen_±"], color=[UP if v < 0.2 else HL if v < 0.4 else DN for v in h["IPC_m/m_%"]],
                ecolor=MUTE, capsize=3)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{p} ({m})" for p, m in zip(h.index, h["mes"])], fontsize=8)
        for i, (p, r) in enumerate(h.iterrows()):
            ax.text(r["IPC_m/m_%"] + r["margen_±"] + 0.03, i, f"{r['IPC_m/m_%']:+.2f} · a/a {r['IPC_interanual_%']:.1f} %",
                    va="center", fontsize=7.5, color=INK)
        ax.axvline(0, color=MUTE, lw=0.6)
    tit(ax, "Próximos datos: IPC m/m estimado (y su interanual)")
    fig.text(0.05, 0.015, "Knotek y Zaman (2017) adaptado. Datos: BCE (IPC armonizado), OCDE (Reino Unido), EIA (Brent), BIS (cambios). Contenido educativo.",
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

    rng = np.random.default_rng(12)
    idx = pd.period_range("1999-01", "2024-12", freq="M")
    n = len(idx)
    oil = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.08, n))) * 50, index=idx)
    estac = np.tile([-0.4, 0.3, 0.5, 0.2, 0.1, 0.0, -0.3, 0.1, 0.2, 0.1, -0.2, 0.0], n // 12 + 1)[:n]
    sub = pd.Series(np.exp(np.cumsum(0.0015 + rng.normal(0, 0.0005, n))) * 100, index=idx)
    tend = ((np.log(sub) - np.log(sub.shift(12))) * 100 / 12).shift(1)
    pi = estac + 0.9 * tend.fillna(0.15) + 0.03 * (np.log(oil).diff() * 100).fillna(0) + rng.normal(0, 0.05, n)
    g = pd.Series(np.exp(np.cumsum(pi / 100)) * 100, index=idx)
    df = tabla_pais(g, sub, oil)
    R = oos(df)
    e_m, e_s = rmse(R, "modelo"), rmse(R, "sin_petroleo")
    check("con efecto real del petroleo, gana al modelo sin petroleo", e_m < e_s, f"({e_m:.3f} frente a {e_s:.3f})")
    check("y su error se acerca al ruido verdadero (0,05)", abs(e_m - 0.05) < 0.02, f"({e_m:.3f})")
    t = R.index[40]
    df2 = df.copy()
    df2.loc[df2.index > t, ["pi", "oil"]] = 99.0
    R2 = oos(df2)
    check("el nowcast de un mes no usa datos posteriores", np.isclose(R.loc[t, "modelo"], R2.loc[t, "modelo"]))
    check("el mes del año se recoge con 12 variables ficticias", X(df.dropna()).shape[1] == 14)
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
    S["tab"].to_csv("nowcast_ipc_g10_paises.csv")
    S["hoy"].to_csv("nowcast_ipc_g10_hoy.csv")
    panel(S, "nowcast_ipc_g10.png", not a.sin_ventana)


if __name__ == "__main__":
    main()
