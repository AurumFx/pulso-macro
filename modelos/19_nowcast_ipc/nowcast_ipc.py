"""
AURUM · Modelo 19 · Nowcast del IPC de EE. UU.
==============================================
Knotek y Zaman (2017), "Nowcasting U.S. headline and core inflation",
Journal of Money, Credit and Banking 49(5). Es el metodo de la Fed de Cleveland.

La idea
-------
El IPC general se mueve mes a mes sobre todo por la energia, y la gasolina se
conoce cada semana, mucho antes del dato. El subyacente cambia despacio: su
mejor estimacion es su propia media de los ultimos 12 meses. Con las dos cosas:
    IPC general m/m = a + b · tendencia del subyacente + c · gasolina del mes
se estima el dato antes de que lo publique el BLS.

REGLAS DE APROBADO (fijadas ANTES de ver ningun resultado)
---------------------------------------------------------
 Objetivo: variacion mensual del IPC general desestacionalizado (%).
 Fuera de muestra 2000-01 a hoy, ventana creciente desde 1991, todo lo que se
 usa en cada mes se conocia antes de publicarse el dato.
 Referencias: (1) el dato del mes anterior, (2) la media de los ultimos 12 meses.
 A. Error cuadratico medio menor que la mejor referencia en 2000-hoy, con la
    prueba de Diebold-Mariano p < 0,05 (unilateral, errores robustos).
 B. Menor error que la mejor referencia en las dos mitades: 2000-2012 y 2013-hoy.
 Si falla A o B, NO pasa.
 C. Matiza: en los meses de shock energetico (la gasolina se mueve mas de un 5 %)
    la ventaja debe ser mayor.
 Limites que se dicen claro: los datos son la version actual (con revisiones
 de la desestacionalizacion), no la publicada en su dia; y no se compara con
 el consenso de analistas, que es de pago.

Datos (gratis): OCDE (IPC general desestacionalizado y subyacente sin
desestacionalizar) y EIA (precio semanal de la gasolina normal en EE. UU.).

Uso:
    python3 nowcast_ipc.py               # informe + panel (nowcast_ipc.png)
    python3 nowcast_ipc.py --test
    python3 nowcast_ipc.py --sin-ventana
Requisitos: pandas, numpy, matplotlib, xlrd (pip install xlrd).
Contenido educativo, no es asesoramiento.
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

_v = tuple(int(x) for x in pd.__version__.split(".")[:2])
FIN_MES = "ME" if _v >= (2, 2) else "M"
CACHE = "datos_cache"
OCDE = "https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0/"
URL_GAS = "https://www.eia.gov/dnav/pet/hist_xls/EMM_EPMR_PTE_NUS_DPGw.xls"
INICIO_OOS = "2000-01-01"
MITAD = "2013-01-01"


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


def descargar(url, nombre):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, nombre)
    if not (os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400):
        req = urllib.request.Request(url, headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)"})
        with urllib.request.urlopen(req, timeout=180, context=_ssl()) as r:
            open(f, "wb").write(r.read())
    return f


def serie_ocde(clave, nombre):
    f = descargar(OCDE + clave + "?startPeriod=1985-01&format=csvfile", nombre)
    d = pd.read_csv(f)
    s = d.set_index(pd.to_datetime(d["TIME_PERIOD"]) + pd.offsets.MonthEnd(0))["OBS_VALUE"].sort_index()
    return s.astype(float)


def cargar():
    general = serie_ocde("USA.M.N.CPI.IX._T.S.", "ipc_general_sa.csv")
    sub = serie_ocde("USA.M.N.CPI.IX._TXCP01_NRG.N.", "ipc_subyacente_nsa.csv")
    f = descargar(URL_GAS, "gasolina_eia.xls")
    g = pd.read_excel(f, sheet_name=1, skiprows=2)
    g.columns = ["fecha", "gasolina"]
    g = g.dropna().set_index("fecha")["gasolina"].astype(float)
    return general, sub, g


def variables(general, sub, gas_sem):
    """Todo en % mensual. Cada fila t solo usa lo que se sabe al acabar el mes t (antes del dato)."""
    pi = general.pct_change() * 100                                  # objetivo: IPC general m/m SA
    tend_sub = ((sub / sub.shift(12)) ** (1 / 12) - 1) * 100          # subyacente: media de 12 meses
    gas_m = gas_sem.resample(FIN_MES).mean()
    gas = gas_m.pct_change() * 100                                    # gasolina: media del mes frente al anterior
    df = pd.DataFrame({"pi": pi, "tend_sub_prev": tend_sub.shift(1), "gas": gas,
                       "pi_prev": pi.shift(1), "pi_media12": pi.rolling(12).mean().shift(1)})
    return df, gas_m


def desestacionalizar(x, hasta):
    """Quita a la gasolina la media de cada mes del año calculada solo con datos hasta 'hasta'."""
    hist = x.loc[:hasta].dropna()
    medias = hist.groupby(hist.index.month).mean()
    return x - x.index.month.map(medias).values


# ---------------------------------------------------------------------------
# Nowcast fuera de muestra
# ---------------------------------------------------------------------------
def ajustar(train):
    X = np.column_stack([np.ones(len(train)), train["tend_sub_prev"], train["gas_sa"]])
    return np.linalg.lstsq(X, train["pi"].values, rcond=None)[0]


def nowcast_oos(df):
    filas = []
    fechas = df.index[(df.index >= INICIO_OOS) & df["pi"].notna()]
    for t in fechas:
        hasta = t - pd.offsets.MonthEnd(1)                           # datos de IPC conocidos: hasta t-1
        d = df.copy()
        d["gas_sa"] = desestacionalizar(d["gas"], hasta)
        train = d.loc[:hasta].dropna(subset=["pi", "tend_sub_prev", "gas_sa"])
        b = ajustar(train)
        x = d.loc[t]
        pred = b[0] + b[1] * x["tend_sub_prev"] + b[2] * x["gas_sa"]
        filas.append({"fecha": t, "real": x["pi"], "modelo": pred, "mes_anterior": x["pi_prev"],
                      "media_12m": x["pi_media12"], "gas": x["gas"]})
    return pd.DataFrame(filas).set_index("fecha").dropna()


def dm(e_modelo, e_ref, lags=3):
    """Diebold-Mariano unilateral: ¿el modelo tiene menos error cuadratico que la referencia?"""
    d = np.asarray(e_ref) ** 2 - np.asarray(e_modelo) ** 2
    n = len(d)
    u = d - d.mean()
    v = u @ u / n
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / n
    t = d.mean() / np.sqrt(v / n)
    return t, 1 - 0.5 * (1 + erf(t / sqrt(2)))


def tabla_errores(R, msk=None):
    x = R if msk is None else R[msk]
    out = {}
    for k in ("modelo", "mes_anterior", "media_12m"):
        e = x["real"] - x[k]
        out[k] = {"meses": len(x), "RMSE_pp": np.sqrt((e ** 2).mean()), "error_abs_pp": e.abs().mean(),
                  "acierto_±0,1_%": (e.abs() <= 0.1).mean() * 100}
    return pd.DataFrame(out).T


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def informe():
    print("Descargando datos (OCDE y EIA)...")
    general, sub, gas_sem = cargar()
    df, gas_m = variables(general, sub, gas_sem)
    print(f"  IPC hasta {general.index[-1]:%Y-%m} · gasolina hasta {gas_sem.index[-1]:%Y-%m-%d} ({gas_sem.iloc[-1]:.3f} $/galón)")
    R = nowcast_oos(df)

    print("\n" + "=" * 78 + "\n NOWCAST DEL IPC GENERAL M/M · fuera de muestra\n" + "=" * 78)
    tramos = {"2000-hoy": None, "2000-2012": R.index < MITAD, "2013-hoy": R.index >= MITAD}
    res = {}
    for nombre, msk in tramos.items():
        t = tabla_errores(R, msk)
        res[nombre] = t
        print(f"\n  [{nombre}]")
        print("    " + t.round(3).to_string().replace("\n", "\n    "))

    print("\n" + "=" * 78 + "\n PRUEBAS DE APROBADO (fijadas antes de ver datos)\n" + "=" * 78)
    t_all = res["2000-hoy"]
    mejor = t_all.loc[["mes_anterior", "media_12m"], "RMSE_pp"].idxmin()
    tdm, p = dm(R["real"] - R["modelo"], R["real"] - R[mejor])
    A = t_all.loc["modelo", "RMSE_pp"] < t_all.loc[mejor, "RMSE_pp"] and p < 0.05
    B = all(res[k].loc["modelo", "RMSE_pp"] < res[k].loc[["mes_anterior", "media_12m"], "RMSE_pp"].min()
            for k in ("2000-2012", "2013-hoy"))
    mejora = (1 - t_all.loc["modelo", "RMSE_pp"] / t_all.loc[mejor, "RMSE_pp"]) * 100
    print(f"  Mejor referencia: {mejor.replace('_', ' ')}.")
    print(f"  A. Menos error que ella y Diebold-Mariano p < 0,05 ... error {mejora:+.0f} % menor, t {tdm:.2f}, "
          f"p {p:.4f}   {'PASA' if A else 'FALLA'}")
    print(f"  B. Menos error en las dos mitades .................. {'PASA' if B else 'FALLA'}")
    shock = R["gas"].abs() > 5
    ts = tabla_errores(R, shock)
    tn = tabla_errores(R, ~shock)
    ms = (1 - ts.loc["modelo", "RMSE_pp"] / ts.loc[["mes_anterior", "media_12m"], "RMSE_pp"].min()) * 100
    mn = (1 - tn.loc["modelo", "RMSE_pp"] / tn.loc[["mes_anterior", "media_12m"], "RMSE_pp"].min()) * 100
    C = ms > mn
    print(f"  C. Ventaja mayor con shock de gasolina (>5 %) ....... {ms:.0f} % en {int(shock.sum())} meses "
          f"frente a {mn:.0f} % en el resto   {'PASA' if C else 'MATIZA'}")
    veredicto = "APROBADO" if (A and B) else "NO PASA"
    print(f"\n  VEREDICTO: {veredicto}")

    # ---- Hoy: nowcast de los meses que aun no se han publicado ----
    print("\n" + "=" * 78 + "\n HOY · nowcast de los proximos datos\n" + "=" * 78)
    ult_ipc = general.index[-1]
    d = df.copy()
    d["gas_sa"] = desestacionalizar(d["gas"], ult_ipc)
    b = ajustar(d.loc[:ult_ipc].dropna(subset=["pi", "tend_sub_prev", "gas_sa"]))
    rec = R[R.index >= R.index[-1] - pd.DateOffset(years=5)]
    rmse5 = np.sqrt(((rec["real"] - rec["modelo"]) ** 2).mean())
    tend = ((sub / sub.shift(12)) ** (1 / 12) - 1) * 100
    medias_gas = d["gas"].loc[:ult_ipc].dropna()
    medias_gas = medias_gas.groupby(medias_gas.index.month).mean()
    print(f"  Ecuacion (con todos los datos): IPC m/m = {b[0]:+.3f} + {b[1]:.2f} x tendencia subyacente "
          f"+ {b[2]:.3f} x gasolina")
    print(f"  Tendencia del subyacente (12 m, {sub.index[-1]:%Y-%m}): {tend.iloc[-1]:.3f} % al mes "
          f"({((1 + tend.iloc[-1] / 100) ** 12 - 1) * 100:.2f} % anualizado)")
    hoy = []
    mes = ult_ipc + pd.offsets.MonthEnd(1)
    while mes <= gas_m.index[-1]:
        semanas = gas_sem[(gas_sem.index > mes - pd.offsets.MonthEnd(1)) & (gas_sem.index <= mes)]
        g = (gas_m.loc[mes] / gas_m.loc[mes - pd.offsets.MonthEnd(1)] - 1) * 100
        g_sa = g - medias_gas.get(mes.month, 0.0)
        pred = b[0] + b[1] * tend.iloc[-1] + b[2] * g_sa
        completo = "mes completo" if len(semanas) >= 4 else f"solo {len(semanas)} semana(s): provisional"
        print(f"  {mes:%Y-%m}: gasolina {g:+.1f} % ({completo}) -> IPC general m/m estimado {pred:+.2f} % "
              f"(margen ±{1.64 * rmse5:.2f} con el error de los ultimos 5 años)")
        hoy.append({"mes": mes, "gas": g, "pred": pred})
        mes = mes + pd.offsets.MonthEnd(1)
    return {"R": R, "res": res, "veredicto": veredicto, "mejor": mejor, "p": p, "mejora": mejora,
            "hoy": pd.DataFrame(hoy), "rmse5": rmse5, "df": df}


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
    R = S["R"]
    fig = plt.figure(figsize=(16, 9.4))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.26, left=0.05, right=0.98, top=0.88, bottom=0.07)
    col = UP if S["veredicto"] == "APROBADO" else DN
    hoy = S["hoy"]
    txt_hoy = " · ".join(f"{r['mes']:%m-%Y}: {r['pred']:+.2f} %" for _, r in hoy.iterrows()) if len(hoy) else ""
    fig.text(0.05, 0.955, "AURUM · 19 · NOWCAST DEL IPC", fontsize=19, weight="bold", color=INK)
    fig.text(0.05, 0.925, f"{S['veredicto']} · {S['mejora']:.0f} % menos error que {S['mejor'].replace('_', ' ')} "
             f"(p {S['p']:.4f}) · próximos datos: {txt_hoy}", fontsize=10, color=col, family="DejaVu Sans Mono")

    def tit(ax, t):
        ax.set_title(t, loc="left", color=INK, fontsize=11)

    ax = fig.add_subplot(gs[0, 0:2])
    x = R[R.index >= R.index[-1] - pd.DateOffset(years=6)]
    ax.bar(x.index, x["real"], width=20, color=MUTE, alpha=0.7, label="IPC real m/m")
    ax.plot(x.index, x["modelo"], color=HL, lw=1.6, marker="o", ms=3, label="nowcast (antes del dato)")
    ax.plot(x.index, x["mes_anterior"], color=BLU, lw=0.9, ls="--", label="dato del mes anterior")
    if len(hoy):
        ax.scatter(hoy["mes"], hoy["pred"], color=UP, s=60, zorder=5, label="próximos datos")
        ax.errorbar(hoy["mes"], hoy["pred"], yerr=1.64 * S["rmse5"], fmt="none", ecolor=UP, capsize=4)
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    ax.set_ylabel("% m/m")
    tit(ax, "Últimos 6 años: nowcast frente al dato real")

    ax = fig.add_subplot(gs[0, 2])
    ax.scatter(R["gas"], R["real"], s=8, color=BLU, alpha=0.6)
    b = np.polyfit(R["gas"], R["real"], 1)
    xs = np.linspace(R["gas"].min(), R["gas"].max(), 10)
    ax.plot(xs, np.polyval(b, xs), color=HL, lw=1.5, label=f"pendiente {b[0]:.3f}")
    ax.set_xlabel("gasolina, % mensual"); ax.set_ylabel("IPC general, % m/m")
    ax.legend(frameon=False, fontsize=8)
    tit(ax, "La gasolina explica el IPC general")

    ax = fig.add_subplot(gs[1, 0])
    for k, c in (("mes_anterior", BLU), ("media_12m", PUR)):
        cum = ((R["real"] - R[k]) ** 2 - (R["real"] - R["modelo"]) ** 2).cumsum()
        ax.plot(cum.index, cum, color=c, lw=1.4, label=f"frente a {k.replace('_', ' ')}")
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.axvline(pd.Timestamp(MITAD), color=MUTE, ls="--", lw=0.8)
    ax.legend(frameon=False, fontsize=8)
    tit(ax, "Ventaja acumulada del nowcast (sube = mejor)")

    ax = fig.add_subplot(gs[1, 1])
    for k, c in (("modelo", HL), ("mes_anterior", BLU), ("media_12m", PUR)):
        r = ((R["real"] - R[k]) ** 2).rolling(36).mean() ** 0.5
        ax.plot(r.index, r, color=c, lw=1.3, label=k.replace("_", " "))
    ax.set_ylabel("pp")
    ax.legend(frameon=False, fontsize=8)
    tit(ax, "Error de 3 años (RMSE)")

    ax = fig.add_subplot(gs[1, 2])
    e = R["real"] - R["modelo"]
    eb = R["real"] - R[S["mejor"]]
    bins = np.linspace(-1, 1, 41)
    ax.hist(eb.clip(-1, 1), bins=bins, color=BLU, alpha=0.5, label=S["mejor"].replace("_", " "))
    ax.hist(e.clip(-1, 1), bins=bins, color=HL, alpha=0.8, label="nowcast")
    ax.set_xlabel("error (pp)")
    ax.legend(frameon=False, fontsize=8)
    tit(ax, "Errores fuera de muestra")
    fig.text(0.05, 0.015, "Knotek y Zaman (2017). Datos: OCDE y EIA. Sin consenso de analistas (de pago). Contenido educativo.",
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

    rng = np.random.default_rng(5)
    idx = pd.date_range("1990-01-31", periods=420, freq=FIN_MES)
    semanas = pd.date_range("1990-01-07", idx[-1], freq="W-MON")
    gas_sem = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.02, len(semanas)))) * 2, index=semanas)
    gas_m = gas_sem.resample(FIN_MES).mean().reindex(idx)
    g = gas_m.pct_change() * 100
    sub = pd.Series(np.exp(np.cumsum(np.full(420, 0.002) + rng.normal(0, 0.0005, 420))) * 100, index=idx)
    tend = ((sub / sub.shift(12)) ** (1 / 12) - 1) * 100
    pi = 0.9 * tend.shift(1) + 0.035 * g + rng.normal(0, 0.05, 420)       # relacion conocida
    general = (1 + pi.fillna(0) / 100).cumprod() * 100
    df, _ = variables(general, sub, gas_sem)
    R = nowcast_oos(df)
    e = np.sqrt(((R["real"] - R["modelo"]) ** 2).mean())
    eb = np.sqrt(((R["real"] - R["mes_anterior"]) ** 2).mean())
    check("con relacion real, el nowcast gana al dato anterior", e < eb, f"({e:.3f} frente a {eb:.3f})")
    check("y su error se acerca al ruido verdadero (0,05)", abs(e - 0.05) < 0.02, f"({e:.3f})")
    t = R.index[100]
    df2 = df.copy()
    df2.loc[df2.index > t, ["pi", "gas"]] = 99.0
    R2 = nowcast_oos(df2)
    check("el nowcast de un mes no usa datos posteriores", np.isclose(R.loc[t, "modelo"], R2.loc[t, "modelo"]))
    tdm, p = dm(np.ones(50) * 0.1, np.ones(50) * 0.1 + rng.normal(0, 1e-9, 50))
    check("Diebold-Mariano con errores iguales: p ≈ 0,5", abs(p - 0.5) < 0.2, f"(p {p:.2f})")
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
    S["R"].to_csv("nowcast_ipc_resultados.csv", index_label="fecha", date_format="%Y-%m-%d")
    panel(S, "nowcast_ipc.png", not a.sin_ventana)


if __name__ == "__main__":
    main()
