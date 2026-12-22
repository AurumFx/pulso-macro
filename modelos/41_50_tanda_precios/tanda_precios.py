"""
AURUM · Modelos 41-50 · Tanda de nowcasts de precios con precios de mercado
==========================================================================
Un motor común y diez modelos. Todos siguen la idea que ya aprobó en los
modelos 19, 25, 34, 36, 38 y 39: un índice de precios oficial se publica
semanas después de cerrar el mes, mientras que los precios de mercado que lo
mueven (energía y divisa) se conocen cada día. Knotek y Zaman (2017, JMCB) para
el IPC; BCE y Bundesbank (2022-2023) para los precios industriales y de
importación.

 41 Zona euro (U2, DE, FR, IT, ES, NL): IPC de carburantes (ECOICOP 07.2.2)
    <- gasolina mayorista NY Harbor en EUR
 42 Zona euro (mismos 6): IPC de electricidad, gas y combustibles del hogar
    (04.5) <- electricidad mayorista DE + Brent en EUR
 43 Suecia: precios industriales (Eurostat) <- electricidad SE3 + Brent en SEK
 44 Noruega: precios industriales (Eurostat) <- Brent en NOK + electricidad NO2
 45 Alemania: precios de importación (Eurostat) <- Brent en EUR + EUR/USD
 46 Canadá: precios industriales IPPI (StatCan 18-10-0266) <- Brent en CAD + CAD/USD
 47 Canadá: precios de materias primas RMPI (StatCan 18-10-0268) <- Brent en CAD + CAD/USD
 48 Japón: precios de producción (Banco de Japón) <- Brent en JPY + JPY/USD
 49 Japón: precios de importación en yenes (Banco de Japón) <- Brent en JPY + JPY/USD
 50 Zona euro (mismos 6): IPC general (HICP) <- electricidad DE + gasolina en EUR

REGLAS DE APROBADO (fijadas ANTES de ver ningún resultado; iguales para los diez)
------------------------------------------------------------------------------
 π_t = 100·Δln(índice), mensual y sin desestacionalizar.
 Cada señal s de mercado entra como s_t y s_t-1, con s = 100·Δln(media mensual).
 Referencia:  π_t = efecto del mes del año + ρ·π_t-1
 Modelo:      referencia + señales (anidado: Clark-West, Newey-West 3 retardos)
 Por país. Estimación desde 2001-01, ventana creciente, mínimo 60 meses; fuera
 de muestra desde 2008-01.
 Un solo país (43-49):
   A. Error cuadrático >= 10 % menor que la referencia y Clark-West p < 0,05.
   B. Menos error en 2008-2016 y en 2017-hoy.
   C. Quitando 2022, sigue con menos error y Clark-West p < 0,05.
 Panel de 6 (41, 42, 50) (Clark-West sobre la media mensual del panel):
   A. Error cuadrático del panel >= 10 % menor y Clark-West p < 0,05.
   B. Menos error en al menos 4 de los 6 y en las dos mitades del panel.
   C. Quitando 2022, el panel sigue con Clark-West p < 0,05.
 Pasa si cumple A, B y C.

Uso:
    python3 tanda_precios.py                 # los diez: informe + 10 paneles PNG
    python3 tanda_precios.py --modelo 46     # solo uno
    python3 tanda_precios.py --test
    python3 tanda_precios.py --sin-ventana
Requisitos: pandas, numpy, matplotlib, xlrd.  Contenido educativo, no es asesoramiento.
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
INICIO_EST = pd.Period("2001-01", "M")
INICIO_OOS = pd.Period("2008-01", "M")
CORTE = pd.Period("2017-01", "M")
EXCLUIR = (pd.Period("2022-01", "M"), pd.Period("2022-12", "M"))
MIN_TRAIN = 60
NOM = {"U2": "Zona euro", "DE": "Alemania", "FR": "Francia", "IT": "Italia", "ES": "España", "NL": "Países Bajos",
       "SE": "Suecia", "NO": "Noruega", "CA": "Canadá", "JP": "Japón"}
EZ = ["U2", "DE", "FR", "IT", "ES", "NL"]
ES_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"


# ---------------------------------------------------------------------------
# Descargas
# ---------------------------------------------------------------------------
def _ssl():
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def bajar(url, nombre, refrescar=True, cuerpo=None, timeout=300):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, nombre)
    if os.path.exists(f) and (not refrescar or time.time() - os.path.getmtime(f) < 86400):
        return f
    for intento in range(4):
        try:
            datos = json.dumps(cuerpo).encode() if cuerpo is not None else None
            req = urllib.request.Request(url, data=datos, headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)",
                                                                   "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout, context=_ssl()) as r:
                b = r.read()
            if b"statusCode" in b[:60] and b"429" in b[:60]:
                raise RuntimeError("429")
            open(f, "wb").write(b)
            return f
        except Exception as e:
            if intento == 3:
                if os.path.exists(f):
                    print(f"  Aviso: no se pudo actualizar {nombre}; uso la copia guardada.")
                    return f
                raise
            time.sleep(100 if "429" in str(e) else 10)


def mensual(s):
    s = s.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))


# --- índices oficiales -------------------------------------------------------
def hicp(area, item):
    url = f"https://data-api.ecb.europa.eu/service/data/HICP/M.{area}.N.{item}.4D0.INX?format=csvdata"
    d = pd.read_csv(bajar(url, f"hicp_{area}_{item}.csv"))
    return mensual(pd.Series(d["OBS_VALUE"].values, index=pd.PeriodIndex(d["TIME_PERIOD"], freq="M")))


def eurostat(nombre, url):
    j = json.load(open(bajar(url, nombre), encoding="utf-8"))
    inv = {v: k for k, v in j["dimension"]["time"]["category"]["index"].items()}
    return mensual(pd.Series({pd.Period(inv[int(k)], "M"): float(v) for k, v in j["value"].items()}))


def ppi_eurostat(g):
    return eurostat(f"eurostat_ppi_{g}.json", ES_URL + f"sts_inppd_m?geo={g}&nace_r2=B-E36&s_adj=NSA&unit=I21"
                    "&indic_bt=PRC_PRR_DOM&format=JSON&lang=EN")


def imp_alemania():
    return eurostat("eurostat_imp_DE.json", ES_URL + "sts_inpi_m?geo=DE&cpa2_1=CPA_B-E36&indic_bt=PRC_IMP&s_adj=NSA"
                    "&unit=I21&format=JSON&lang=EN")


def statcan(pid, nombre):
    cuerpo = [{"productId": pid, "coordinate": "1.1.0.0.0.0.0.0.0.0", "latestN": 600}]
    j = json.load(open(bajar("https://www150.statcan.gc.ca/t1/wds/rest/getDataFromCubePidCoordAndLatestNPeriods",
                             nombre, cuerpo=cuerpo), encoding="utf-8"))
    pts = j[0]["object"]["vectorDataPoint"]
    return mensual(pd.Series({pd.Period(p["refPer"][:7], "M"): float(p["value"]) for p in pts if p["value"] is not None}))


def boj(code):
    url = f"https://www.stat-search.boj.or.jp/api/v1/getDataCode?format=json&lang=en&db=PR01&startDate=199001&code={code}"
    r = json.load(open(bajar(url, f"boj_{code}.json"), encoding="utf-8"))["RESULTSET"][0]["VALUES"]
    return mensual(pd.Series({pd.Period(f"{str(d)[:4]}-{str(d)[4:]}", "M"): v for d, v in
                              zip(r["SURVEY_DATES"], r["VALUES"]) if v is not None}, dtype=float))


# --- precios de mercado --------------------------------------------------------
def eia(nombre, codigo):
    d = pd.read_excel(bajar(f"https://www.eia.gov/dnav/pet/hist_xls/{codigo}.xls", nombre), sheet_name="Data 1",
                      skiprows=2)
    d.columns = ["fecha", "v"]
    d["fecha"] = pd.to_datetime(d["fecha"])
    s = d.dropna().set_index("fecha")["v"].astype(float)
    per = s.index.to_period("M")
    return s.groupby(per).mean(), s.groupby(per).size()


def fx():
    d = pd.read_csv(bajar("https://stats.bis.org/api/v1/data/WS_XRU/M.XM+SE+NO+CA+JP..A?startPeriod=1989-01&format=csv",
                          "bis_fx.csv"), usecols=["REF_AREA", "TIME_PERIOD", "OBS_VALUE"])
    p = d.pivot_table(index="TIME_PERIOD", columns="REF_AREA", values="OBS_VALUE")
    p.index = pd.PeriodIndex(p.index, freq="M")
    return p.sort_index()                       # moneda local por USD


ELEC = {"DE": [("el_DE.json", "Elspotprices", "DE", "2000-01-01", "2025-10-01", "HourUTC", "SpotPriceEUR", False),
               ("el_DA_DE.json", "DayAheadPrices", "DE", "2025-10-01", None, "TimeUTC", "DayAheadPriceEUR", True)],
        "SE3": [("el_SE.json", "Elspotprices", "SE", "2000-01-01", "2011-01-01", "HourUTC", "SpotPriceEUR", False),
                ("el_SYS.json", "Elspotprices", "SYSTEM", "2010-01-01", "2011-11-01", "HourUTC", "SpotPriceEUR", False),
                ("el_SE3.json", "Elspotprices", "SE3", "2011-11-01", "2025-10-01", "HourUTC", "SpotPriceEUR", False),
                ("el_DA_SE3.json", "DayAheadPrices", "SE3", "2025-10-01", None, "TimeUTC", "DayAheadPriceEUR", True)],
        "NO2": [("el_NO2.json", "Elspotprices", "NO2", "2000-01-01", "2025-10-01", "HourUTC", "SpotPriceEUR", False),
                ("el_DA_NO2.json", "DayAheadPrices", "NO2", "2025-10-01", None, "TimeUTC", "DayAheadPriceEUR", True)]}


def electricidad(zona):
    partes = []
    for archivo, ds, area, ini, fin, ct, cp, refr in ELEC[zona]:
        q = {"start": ini, "filter": json.dumps({"PriceArea": [area]}), "columns": f"{ct},{cp}", "limit": 0}
        if fin:
            q["end"] = fin
        f = bajar("https://api.energidataservice.dk/dataset/" + ds + "?" + urllib.parse.urlencode(q), archivo,
                  refrescar=refr)
        r = pd.DataFrame(json.load(open(f, encoding="utf-8"))["records"]).dropna()
        s = pd.Series(r[cp].astype(float).values, index=pd.to_datetime(r[ct]) + pd.Timedelta(hours=1))
        s = s[s.index >= pd.Timestamp(ini)]
        if fin:
            s = s[s.index < pd.Timestamp(fin)]
        partes.append(s)
    h = pd.concat(partes).sort_index()
    h = h[~h.index.duplicated(keep="last")]
    per = h.index.to_period("M")
    return h.groupby(per).mean().clip(lower=1.0), pd.Series(h.index.normalize(), index=h.index).groupby(per).nunique()


class Mercado:
    """Carga perezosa de las series de mercado (niveles mensuales y días con dato)."""

    def __init__(self):
        self._c = {}

    def _get(self, k, f):
        if k not in self._c:
            self._c[k] = f()
        return self._c[k]

    def fx(self):
        return self._get("fx", fx)

    def en(self, usd, mon):
        nivel, dias = usd
        return (nivel * self.fx()[mon].reindex(nivel.index).ffill()).dropna(), dias

    def señal(self, nombre):
        """Devuelve (nivel mensual, días con dato) de la señal pedida."""
        tipo, arg = nombre.split(":")
        if tipo == "brent":
            return self.en(self._get("brent", lambda: eia("brent_eia.xls", "RBRTEd")), arg)
        if tipo == "gasolina":
            return self.en(self._get("gas", lambda: eia("gasolina_nyh.xls", "EER_EPMRU_PF4_Y35NY_DPGd")), arg)
        if tipo == "elec":
            zona, mon = arg.split("/")
            nivel, dias = self._get("el" + zona, lambda: electricidad(zona))
            if mon == "EUR":
                return nivel, dias
            loc_por_eur = (self.fx()[mon] / self.fx()["XM"]).reindex(nivel.index).ffill()
            return (nivel * loc_por_eur).dropna(), dias
        if tipo == "fx":
            s = self.fx()[arg].dropna()
            return s, pd.Series(30, index=s.index)
        raise ValueError(nombre)


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
MODELOS = {
    41: dict(titulo="Zona euro: IPC de carburantes con la gasolina mayorista en EUR", panel=True,
             paises=EZ, objetivo=lambda a: hicp(a, "072200"), señales=["gasolina:XM"],
             nombres={"gasolina:XM": "gasolina NY en EUR"}, fuente="BCE (HICP 072200), EIA, BIS"),
    42: dict(titulo="Zona euro: IPC de electricidad, gas y combustibles del hogar con electricidad DE y Brent",
             panel=True, paises=EZ, objetivo=lambda a: hicp(a, "045000"), señales=["elec:DE/EUR", "brent:XM"],
             nombres={"elec:DE/EUR": "electricidad DE", "brent:XM": "Brent en EUR"},
             fuente="BCE (HICP 045000), Energinet, EIA, BIS"),
    43: dict(titulo="Suecia: precios industriales con electricidad SE3 y Brent en SEK", panel=False,
             paises=["SE"], objetivo=lambda a: ppi_eurostat("SE"), señales=["elec:SE3/SE", "brent:SE"],
             nombres={"elec:SE3/SE": "electricidad SE3 en SEK", "brent:SE": "Brent en SEK"},
             fuente="Eurostat (sts_inppd_m), Energinet, EIA, BIS"),
    44: dict(titulo="Noruega: precios industriales con Brent en NOK y electricidad NO2", panel=False,
             paises=["NO"], objetivo=lambda a: ppi_eurostat("NO"), señales=["brent:NO", "elec:NO2/NO"],
             nombres={"brent:NO": "Brent en NOK", "elec:NO2/NO": "electricidad NO2 en NOK"},
             fuente="Eurostat (sts_inppd_m), Energinet, EIA, BIS"),
    45: dict(titulo="Alemania: precios de importación con Brent en EUR y EUR/USD", panel=False,
             paises=["DE"], objetivo=lambda a: imp_alemania(), señales=["brent:XM", "fx:XM"],
             nombres={"brent:XM": "Brent en EUR", "fx:XM": "EUR por USD"}, fuente="Eurostat (sts_inpi_m), EIA, BIS"),
    46: dict(titulo="Canadá: precios industriales (IPPI) con Brent en CAD y CAD/USD", panel=False,
             paises=["CA"], objetivo=lambda a: statcan(18100266, "statcan_ippi.json"), señales=["brent:CA", "fx:CA"],
             nombres={"brent:CA": "Brent en CAD", "fx:CA": "CAD por USD"},
             fuente="Statistics Canada (18-10-0266), EIA, BIS"),
    47: dict(titulo="Canadá: precios de materias primas (RMPI) con Brent en CAD y CAD/USD", panel=False,
             paises=["CA"], objetivo=lambda a: statcan(18100268, "statcan_rmpi.json"), señales=["brent:CA", "fx:CA"],
             nombres={"brent:CA": "Brent en CAD", "fx:CA": "CAD por USD"},
             fuente="Statistics Canada (18-10-0268), EIA, BIS"),
    48: dict(titulo="Japón: precios de producción con Brent en JPY y JPY/USD", panel=False,
             paises=["JP"], objetivo=lambda a: boj("PRCG20_2200000000"), señales=["brent:JP", "fx:JP"],
             nombres={"brent:JP": "Brent en JPY", "fx:JP": "JPY por USD"}, fuente="Banco de Japón (CGPI), EIA, BIS"),
    49: dict(titulo="Japón: precios de importación en yenes con Brent en JPY y JPY/USD", panel=False,
             paises=["JP"], objetivo=lambda a: boj("PRCG20_2600000000"), señales=["brent:JP", "fx:JP"],
             nombres={"brent:JP": "Brent en JPY", "fx:JP": "JPY por USD"}, fuente="Banco de Japón (CGPI), EIA, BIS"),
    50: dict(titulo="Zona euro: IPC general con electricidad DE y gasolina en EUR", panel=True,
             paises=EZ, objetivo=lambda a: hicp(a, "000000"), señales=["elec:DE/EUR", "gasolina:XM"],
             nombres={"elec:DE/EUR": "electricidad DE", "gasolina:XM": "gasolina NY en EUR"},
             fuente="BCE (HICP 000000), Energinet, EIA, BIS"),
}


# ---------------------------------------------------------------------------
# Motor
# ---------------------------------------------------------------------------
def preparar(indice, señales):
    """señales: {nombre: (nivel, dias)} -> DataFrame con pi, pi1, señales y sus retardos."""
    fin = max([indice.index.max()] + [n.index.max() for n, _ in señales.values()])
    idx = pd.period_range(INICIO_EST - 2, fin, freq="M")
    pi = 100 * np.log(indice.reindex(idx)).diff()
    D = pd.DataFrame({"pi": pi, "pi1": pi.shift(1)}, index=idx)
    cols = []
    for k, (nivel, _) in señales.items():
        s = 100 * np.log(nivel.reindex(idx)).diff()
        D[k], D[k + "_1"] = s, s.shift(1)
        cols += [k, k + "_1"]
    D["mes_año"] = [x.month for x in idx]
    D["dias"] = list(señales.values())[0][1].reindex(idx)
    return D[D.index >= INICIO_EST], cols


def X(df, cols):
    dm = np.column_stack([(df["mes_año"].values == m).astype(float) for m in range(1, 13)])
    return np.column_stack([dm, df["pi1"]] + [df[c] for c in cols])


def ols(A, y):
    return np.linalg.lstsq(A, y, rcond=None)[0]


def oos(D, cols, inicio=INICIO_OOS, min_train=MIN_TRAIN):
    D = D.dropna(subset=["pi", "pi1"] + cols)
    filas = []
    for t in D.index[D.index >= inicio]:
        tr = D[D.index < t]
        if len(tr) < min_train:
            continue
        bm, br = ols(X(tr, cols), tr["pi"].values), ols(X(tr, []), tr["pi"].values)
        h = D.loc[[t]]
        filas.append((t, h["pi"].iloc[0], float((X(h, cols) @ bm)[0]), float((X(h, []) @ br)[0])))
    return pd.DataFrame(filas, columns=["mes", "real", "modelo", "ref"])


def nw_t(x, lags=3):
    x = np.asarray(x, float)
    n = len(x)
    if n < 10:
        return np.nan
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / sqrt(v / n) if v > 0 else np.nan


def clark_west(R):
    f = (R["real"] - R["ref"]) ** 2 - ((R["real"] - R["modelo"]) ** 2 - (R["ref"] - R["modelo"]) ** 2)
    t = nw_t(f.groupby(R["mes"]).mean().sort_index().values)
    return t, (1 - 0.5 * (1 + erf(t / sqrt(2)))) if np.isfinite(t) else np.nan


def mejora(R):
    return 1 - ((R["real"] - R["modelo"]) ** 2).mean() / ((R["real"] - R["ref"]) ** 2).mean()


def veredicto(R, panel):
    m, (t, p) = mejora(R), clark_west(R)
    m1, m2 = mejora(R[R["mes"] < CORTE]), mejora(R[R["mes"] >= CORTE])
    S = R[(R["mes"] < EXCLUIR[0]) | (R["mes"] > EXCLUIR[1])]
    ms, (ts, ps) = mejora(S), clark_west(S)
    por = {a: mejora(R[R["pais"] == a]) for a in R["pais"].unique()}
    n_ok = sum(v > 0 for v in por.values())
    A = m >= 0.10 and p < 0.05
    if panel:
        B = n_ok >= 4 and m1 > 0 and m2 > 0
        C = ps < 0.05
    else:
        B = m1 > 0 and m2 > 0
        C = ms > 0 and ps < 0.05
    return dict(m=m, t=t, p=p, m1=m1, m2=m2, ms=ms, ps=ps, por=por, n_ok=n_ok, A=A, B=B, C=C, paso=A and B and C)


def ejecutar(n, mk):
    cfg = MODELOS[n]
    señ = {k: mk.señal(k) for k in cfg["señales"]}
    todos, hoy, series = [], [], {}
    for a in cfg["paises"]:
        ind = cfg["objetivo"](a)
        series[a] = ind
        D, cols = preparar(ind, señ)
        R = oos(D, cols)
        R["pais"] = a
        todos.append(R)
        Dc = D.dropna(subset=["pi", "pi1"] + cols)
        b, br = ols(X(Dc, cols), Dc["pi"].values), ols(X(Dc, []), Dc["pi"].values)
        rr = R[R["mes"] >= CORTE]
        e_t = float(np.sqrt(((rr["real"] - rr["modelo"]) ** 2).mean()))
        ult = ind.dropna().index[-1]
        pi_prev, nivel = D.loc[ult, "pi"], ind[ult]
        for mes in [x for x in D.index if x > ult and D.loc[x, cols].notna().all()]:
            fila = D.loc[[mes]].copy()
            fila["pi1"] = pi_prev
            nc, nr = float((X(fila, cols) @ b)[0]), float((X(fila, []) @ br)[0])
            nivel = nivel * np.exp(nc / 100)
            base = ind.get(mes - 12, np.nan)
            ia = nivel / base - 1 if np.isfinite(base) else np.nan
            nd = D.loc[mes, "dias"]
            estado = "parcial" if (np.isfinite(nd) and nd < 18) else "completo"
            hoy.append(dict(modelo=n, pais=a, mes=str(mes), nowcast_mm=nc, sin_mercado_mm=nr, interanual=ia,
                            banda=e_t, estado=estado, ultimo_oficial=str(ult),
                            ultimo_ia=float(ind[ult] / ind[ult - 12] - 1)))
            pi_prev = nc
    R = pd.concat(todos, ignore_index=True)
    return dict(n=n, cfg=cfg, R=R, v=veredicto(R, cfg["panel"]), hoy=hoy, series=series)


def imprimir(res):
    n, cfg, v = res["n"], res["cfg"], res["v"]
    print(f"\n=== Modelo {n} · {cfg['titulo']} ===")
    print(f"  Fuera de muestra: {len(res['R'])} meses-país ({res['R']['mes'].min()} a {res['R']['mes'].max()})")
    print(f"  Error cuadrático: {v['m']:+.1%} frente a la referencia · Clark-West t {v['t']:.2f}, p {v['p']:.5f}")
    if cfg["panel"]:
        print("  Por país: " + " · ".join(f"{NOM[a]} {x:+.0%}" for a, x in v["por"].items()))
    print(f"  2008-2016 {v['m1']:+.1%} · 2017-hoy {v['m2']:+.1%} · sin 2022 {v['ms']:+.1%} (p {v['ps']:.5f})")
    print(f"  A {'OK' if v['A'] else 'NO'} · B {'OK' if v['B'] else 'NO'} · C {'OK' if v['C'] else 'NO'}  ->  "
          f"MODELO {n} {'APROBADO' if v['paso'] else 'NO PASA'}")
    for h in res["hoy"]:
        print(f"    Hoy {NOM[h['pais']]} {h['mes']}: {h['nowcast_mm']:+.2f} % m/m (sin mercado {h['sin_mercado_mm']:+.2f})"
              f" -> interanual ~{h['interanual']:+.1%} (último oficial {h['ultimo_oficial']}: {h['ultimo_ia']:+.1%})"
              f" · {h['estado']}")


# ---------------------------------------------------------------------------
# Panel (fondo negro)
# ---------------------------------------------------------------------------
def panel(res, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "black", "axes.facecolor": "black", "savefig.facecolor": "black",
                         "text.color": "white", "axes.labelcolor": "white", "xtick.color": "#bbbbbb",
                         "ytick.color": "#bbbbbb", "axes.edgecolor": "#444444", "font.size": 9})
    n, cfg, v, R = res["n"], res["cfg"], res["v"], res["R"]
    fig = plt.figure(figsize=(15, 8.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.45, 1, 1.05], hspace=0.42, wspace=0.3,
                          left=0.05, right=0.98, top=0.87, bottom=0.08)
    fig.suptitle(f"AURUM · Modelo {n} · {cfg['titulo']}", fontsize=14, fontweight="bold", x=0.02, ha="left", y=0.975)
    fig.text(0.02, 0.925, f"Fuera de muestra desde 2008: {v['m']:+.0%} de error cuadrático frente al modelo sin precios de "
             f"mercado (Clark-West p {v['p']:.4f}) · 2008-2016 {v['m1']:+.0%} / 2017-hoy {v['m2']:+.0%} · sin 2022 "
             f"{v['ms']:+.0%} · {'APROBADO' if v['paso'] else 'NO PASA: solo contexto'}", color="#cccccc", fontsize=9.5)

    def tit(ax, t):
        ax.set_title(t, loc="left", fontsize=10.5, fontweight="bold", color="white")
        ax.grid(color="#222222", lw=0.6)

    a0 = cfg["paises"][0]
    ax = fig.add_subplot(gs[0, 0])
    r0 = R[(R["pais"] == a0) & (R["mes"] >= pd.Period("2021-01", "M"))]
    x = [m.to_timestamp() for m in r0["mes"]]
    ax.bar(x, r0["real"], width=20, color="#555555", label="real (% m/m)")
    ax.plot(x, r0["modelo"], color="#ffb000", lw=1.3, label="nowcast con mercado")
    ax.plot(x, r0["ref"], color="#00bfff", lw=0.8, alpha=0.7, label="sin mercado")
    for h in [h for h in res["hoy"] if h["pais"] == a0]:
        ax.scatter([pd.Period(h["mes"], "M").to_timestamp()], [h["nowcast_mm"]], color="#ff4d4d", s=40, zorder=5)
    ax.axhline(0, color="#666666", lw=0.6)
    ax.legend(fontsize=7.5, facecolor="black", edgecolor="#444444", loc="upper right", ncol=3)
    tit(ax, f"{NOM[a0]}: real y estimado fuera de muestra (punto rojo = hoy)")

    ax = fig.add_subplot(gs[1, 0])
    colores = ["#ffffff", "#ffb000", "#00bfff", "#2ecc71", "#ff6b6b", "#c39bd3"]
    for i, a in enumerate(cfg["paises"]):
        s = res["series"][a]
        ia = (s / s.shift(12) - 1) * 100
        ia = ia[ia.index >= pd.Period("2019-01", "M")].dropna()
        ax.plot(ia.index.to_timestamp(), ia.values, color=colores[i % 6], lw=1.3 if i == 0 else 0.9, label=NOM[a])
        for h in [h for h in res["hoy"] if h["pais"] == a and np.isfinite(h["interanual"])]:
            ax.scatter([pd.Period(h["mes"], "M").to_timestamp()], [h["interanual"] * 100], color=colores[i % 6], s=22,
                       zorder=5, edgecolor="#ff4d4d")
    ax.axhline(0, color="#666666", lw=0.6)
    ax.legend(fontsize=7, facecolor="black", edgecolor="#444444", loc="upper left", ncol=3)
    tit(ax, "Interanual (%) · puntos = nowcast")

    ax = fig.add_subplot(gs[0, 1])
    if cfg["panel"]:
        f = sorted(v["por"].items(), key=lambda z: z[1])
        ax.barh([NOM[a] for a, _ in f], [x * 100 for _, x in f], color=["#2ecc71" if x > 0 else "#ff4d4d" for _, x in f])
        tit(ax, "Mejora por economía (%)")
    else:
        et = ["Total", "2008-2016", "2017-hoy", "Sin 2022"]
        vals = [v["m"], v["m1"], v["m2"], v["ms"]]
        ax.barh(et[::-1], [x * 100 for x in vals[::-1]], color=["#2ecc71" if x > 0 else "#ff4d4d" for x in vals[::-1]])
        tit(ax, "Mejora del error por periodo (%)")
    ax.axvline(0, color="#888888", lw=0.7)

    ax = fig.add_subplot(gs[1, 1])
    ax.scatter(R["modelo"], R["real"], s=7, color="#ffb000", alpha=0.45)
    lim = float(np.nanpercentile(np.abs(R[["modelo", "real"]].values), 99.5)) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color="#666666", ls="--", lw=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("nowcast (% m/m)")
    ax.set_ylabel("real (% m/m)")
    tit(ax, "Nowcast frente a real")

    ax = fig.add_subplot(gs[:, 2])
    ax.axis("off")
    ax.text(0, 0.99, "Nowcast (% m/m · interanual)", fontsize=11, fontweight="bold", va="top")
    y = 0.93
    for a in cfg["paises"]:
        hs = [h for h in res["hoy"] if h["pais"] == a]
        if not hs:
            continue
        ax.text(0, y, f"{NOM[a]} (último {hs[0]['ultimo_oficial']}: {hs[0]['ultimo_ia']:+.1%})", fontsize=9.5,
                fontweight="bold", va="top")
        y -= 0.04
        for h in hs:
            d = h["nowcast_mm"] - h["sin_mercado_mm"]
            col = "#ff4d4d" if d >= 0.2 else ("#2ecc71" if d <= -0.2 else "#ffb000")
            ax.text(0.02, y, f"{h['mes']}: {h['nowcast_mm']:+.2f} % · ~{h['interanual']:+.1%} ({h['estado']})",
                    fontsize=8.8, va="top", color=col)
            y -= 0.035
        y -= 0.012
    señales = ", ".join(cfg["nombres"].values())
    ax.text(0, max(y - 0.01, 0.12), f"Señales: {señales}\n(mes y mes anterior). Rojo: el mercado empuja\nal alza; "
            "verde: a la baja.", fontsize=8.5, va="top", color="#bbbbbb", linespacing=1.4)
    fig.text(0.02, 0.01, f"Fuentes: {cfg['fuente']}. Contenido educativo, no es asesoramiento.", fontsize=7.5,
             color="#888888")
    fig.savefig(ruta, dpi=125)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Pruebas
# ---------------------------------------------------------------------------
def pruebas():
    ok = True

    def check(nombre, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'OK' if cond else 'FALLO'}] {nombre} {extra}")

    print("Pruebas del motor 41-50")
    rng = np.random.default_rng(41)
    n = 300
    idx = pd.period_range("2000-11", periods=n, freq="M")
    s1, s2 = rng.normal(0, 8, n), rng.normal(0, 3, n)
    niv1 = pd.Series(50 * np.exp(np.cumsum(s1) / 100), index=idx)
    niv2 = pd.Series(1.2 * np.exp(np.cumsum(s2) / 100), index=idx)
    dias = pd.Series(30, index=idx)

    def sim(beta):
        pi = np.zeros(n)
        for t in range(1, n):
            pi[t] = 0.1 + 0.15 * np.sin(2 * np.pi * t / 12) + 0.2 * pi[t - 1] + beta * s1[t] + beta * s2[t - 1] \
                + rng.normal(0, 0.3)
        ind = pd.Series(100 * np.exp(np.cumsum(pi) / 100), index=idx)
        D, cols = preparar(ind, {"a": (niv1, dias), "b": (niv2, dias)})
        R = oos(D, cols)
        R["pais"] = "X"
        return D, cols, R

    D, cols, R = sim(0.05)
    check("señales en % logarítmico", np.allclose(D["a"].values, s1[2:]) and np.allclose(D["b_1"].values[1:], s2[2:-1]))
    v = veredicto(R, False)
    check("señal real: aprueba", v["paso"], f"({v['m']:+.1%}, p {v['p']:.4f})")
    _, _, R0 = sim(0.0)
    check("sin señal: no aprueba", not veredicto(R0, False)["paso"], f"({mejora(R0):+.1%})")
    check("fuera de muestra desde 2008-01", R["mes"].min() == INICIO_OOS)
    print("TODAS LAS PRUEBAS OK" if ok else "HAY FALLOS")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--sin-ventana", action="store_true")
    ap.add_argument("--modelo", type=int, default=None)
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if a.test:
        sys.exit(0 if pruebas() else 1)
    mk = Mercado()
    lista = [a.modelo] if a.modelo else sorted(MODELOS)
    resumen, hoy = [], []
    for n in lista:
        try:
            res = ejecutar(n, mk)
        except Exception as e:
            print(f"\n=== Modelo {n}: ERROR de datos ({e}) ===")
            continue
        imprimir(res)
        panel(res, f"modelo_{n}.png")
        v = res["v"]
        resumen.append(dict(modelo=n, titulo=res["cfg"]["titulo"], mejora=v["m"], p=v["p"], mitad1=v["m1"],
                            mitad2=v["m2"], sin_2022=v["ms"], p_sin_2022=v["ps"],
                            veredicto="APROBADO" if v["paso"] else "NO PASA"))
        hoy += res["hoy"]
    pd.DataFrame(resumen).to_csv("tanda_veredictos.csv", index=False)
    pd.DataFrame(hoy).to_csv("tanda_hoy.csv", index=False)
    print("\nResumen:")
    for r in resumen:
        print(f"  {r['modelo']}  {r['veredicto']:<9} {r['mejora']:+6.1%}  p {r['p']:.4f}  · {r['titulo']}")
    print("\nPaneles guardados: modelo_NN.png")
    if not a.sin_ventana:
        import subprocess
        for n in lista:
            if os.path.exists(f"modelo_{n}.png"):
                try:
                    subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", f"modelo_{n}.png"])
                except Exception:
                    pass


if __name__ == "__main__":
    main()
