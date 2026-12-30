"""Precios de fábrica y de importación: el dato del mes, semanas antes de que se publique.

    python -m pulso.precios            estima, sella lo nuevo y actualiza el marcador
    python -m pulso.precios --ver      enseña las estimaciones sin guardar nada
    python -m pulso.precios --validar  repite la validación completa

La energía y la divisa se conocen cada día; el índice oficial tarda semanas. Regresión mensual con el
mes del año, el dato anterior y el cambio de las señales en el mes y en el mes previo.
"""
import argparse
import datetime as dt
import json
import time
import urllib.parse
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import requests

CARPETA, MARCADOR = Path("sellos/precios"), Path("marcador_precios.csv")
INICIO, FUERA, CORTE = pd.Period("2001-01", "M"), pd.Period("2008-01", "M"), pd.Period("2017-01", "M")
CHOQUE = (pd.Period("2022-01", "M"), pd.Period("2022-12", "M"))

# clave: (nombre, fuente del dato, señales)
MODELOS = {
    "alemania": ("Alemania, precios de fábrica", ("eurostat", "DE"), ("luz:DE", "brent:XM")),
    "zona_euro": ("Zona euro, precios de fábrica", ("eurostat", "EA20"), ("luz:DE", "brent:XM")),
    "francia": ("Francia, precios de fábrica", ("eurostat", "FR"), ("luz:DE", "brent:XM")),
    "italia": ("Italia, precios de fábrica", ("eurostat", "IT"), ("luz:DE", "brent:XM")),
    "espana": ("España, precios de fábrica", ("eurostat", "ES"), ("luz:DE", "brent:XM")),
    "paises_bajos": ("Países Bajos, precios de fábrica", ("eurostat", "NL"), ("luz:DE", "brent:XM")),
    "suecia": ("Suecia, precios de fábrica", ("eurostat", "SE"), ("luz:SE3:SE", "brent:SE")),
    "alemania_importacion": ("Alemania, precios de importación", ("eurostat_imp", "DE"), ("brent:XM", "fx:XM")),
    "canada": ("Canadá, precios de fábrica", ("statcan", 18100266), ("brent:CA", "fx:CA")),
    "japon": ("Japón, precios de fábrica", ("boj", "PRCG20_2200000000"), ("brent:JP", "fx:JP")),
}


# ---------------------------------------------------------------- descargas
def _bajar(url, cuerpo=None):
    for intento in range(4):
        try:
            r = requests.request("POST" if cuerpo else "GET", url, json=cuerpo, timeout=(20, 120), headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)"})
            if r.status_code == 429:
                time.sleep(min(int(r.headers.get("Retry-After") or 100), 180) + 5)
                continue
            r.raise_for_status()
            return r
        except requests.RequestException:
            if intento == 3:
                raise
            time.sleep(5 * (intento + 1))
    raise RuntimeError(f"La fuente limita las peticiones: {url[:80]}")


def _mensual(s):
    s = s.dropna().sort_index()
    return s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))


def oficial(tipo, arg):
    if tipo in ("eurostat", "eurostat_imp"):
        q = (f"sts_inppd_m?geo={arg}&nace_r2=B-E36&indic_bt=PRC_PRR_DOM" if tipo == "eurostat"
             else f"sts_inpi_m?geo={arg}&cpa2_1=CPA_B-E36&indic_bt=PRC_IMP")
        j = _bajar(f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{q}&s_adj=NSA&unit=I21&format=JSON&lang=EN").json()
        mes = {v: k for k, v in j["dimension"]["time"]["category"]["index"].items()}
        return _mensual(pd.Series({pd.Period(mes[int(k)], "M"): float(v) for k, v in j["value"].items()}))
    if tipo == "statcan":
        j = _bajar("https://www150.statcan.gc.ca/t1/wds/rest/getDataFromCubePidCoordAndLatestNPeriods",
                   [{"productId": arg, "coordinate": "1.1.0.0.0.0.0.0.0.0", "latestN": 600}]).json()
        return _mensual(pd.Series({pd.Period(p["refPer"][:7], "M"): float(p["value"])
                                   for p in j[0]["object"]["vectorDataPoint"] if p["value"] is not None}))
    r = _bajar(f"https://www.stat-search.boj.or.jp/api/v1/getDataCode?format=json&lang=en&db=PR01&startDate=199001&code={arg}"
               ).json()["RESULTSET"][0]["VALUES"]
    return _mensual(pd.Series({pd.Period(f"{str(d)[:4]}-{str(d)[4:]}", "M"): v
                               for d, v in zip(r["SURVEY_DATES"], r["VALUES"]) if v is not None}, dtype=float))


class Mercado:
    """Medias mensuales de Brent, electricidad y divisas, y cuántos días tiene cada mes."""

    def __init__(self):
        self.c = {}

    def _una(self, k, f):
        if k not in self.c:
            try:
                self.c[k] = f()
            except Exception as e:  # si una fuente cae, no se vuelve a esperar por ella en cada serie
                self.c[k] = e
        if isinstance(self.c[k], Exception):
            raise self.c[k]
        return self.c[k]

    def divisas(self):
        """Moneda local por dólar (BPI; si no responde, BCE)."""
        def f():
            import io
            try:
                t = _bajar("https://stats.bis.org/api/v1/data/WS_XRU/M.XM+SE+CA+JP..A?startPeriod=1989-01&format=csv").text
                p = pd.read_csv(io.StringIO(t)).pivot_table(index="TIME_PERIOD", columns="REF_AREA", values="OBS_VALUE")
                p.index = pd.PeriodIndex(p.index, freq="M")
                p = p.sort_index()
            except Exception as e:  # el BPI se cae a veces: entonces todo sale del BCE, que empieza en 1999
                print(f"  aviso: el BPI no responde ({type(e).__name__}); divisas del BCE desde 1999")
                p = pd.DataFrame(columns=["XM", "SE", "CA", "JP"], index=pd.PeriodIndex(["1998-12"], freq="M"), dtype=float)
            # el BPI puede tardar en publicar el último mes: se completa con los tipos de referencia del BCE
            t = _bajar(f"https://data-api.ecb.europa.eu/service/data/EXR/M.USD+SEK+CAD+JPY.EUR.SP00.A?startPeriod={p.index[-1]}&format=csvdata").text
            e = pd.read_csv(io.StringIO(t)).pivot_table(index="TIME_PERIOD", columns="CURRENCY", values="OBS_VALUE")
            e.index = pd.PeriodIndex(e.index, freq="M")
            e = pd.DataFrame({"XM": 1 / e.USD, "SE": e.SEK / e.USD, "CA": e.CAD / e.USD, "JP": e.JPY / e.USD})
            return pd.concat([p, e[e.index > p.index[-1]]]).sort_index().dropna(how="all")
        return self._una("fx", f)

    def brent(self):
        def f():
            import io
            d = pd.read_excel(io.BytesIO(_bajar("https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls").content), sheet_name="Data 1", skiprows=2)
            d.columns = ["f", "v"]
            s = d.dropna().assign(f=lambda x: pd.to_datetime(x.f)).set_index("f").v.astype(float)
            g = s.groupby(s.index.to_period("M"))
            return g.mean(), g.size()
        return self._una("brent", f)

    def _luz_cruda(self, base):
        """Precio horario de todas las zonas en una sola petición: la fuente limita cuántas se hacen."""
        ct, cp = ("HourUTC", "SpotPriceEUR") if base == "Elspotprices" else ("TimeUTC", "DayAheadPriceEUR")
        rango = {"start": "2000-01-01", "end": "2025-10-01"} if base == "Elspotprices" else {"start": "2025-10-01"}
        zonas = ["DE", "SE", "SYSTEM", "SE3"] if base == "Elspotprices" else ["DE", "SE3"]

        def f():
            q = {**rango, "filter": json.dumps({"PriceArea": zonas}), "columns": f"{ct},PriceArea,{cp}", "limit": 0}
            r = pd.DataFrame(_bajar(f"https://api.energidataservice.dk/dataset/{base}?" + urllib.parse.urlencode(q)).json()["records"]).dropna()
            r["t"] = pd.to_datetime(r[ct]) + pd.Timedelta(hours=1)
            return {z: g.set_index("t")[cp].astype(float).sort_index() for z, g in r.groupby("PriceArea")}
        return self._una("luz" + base, f)

    def luz(self, zona):
        a, b = self._luz_cruda("Elspotprices"), self._luz_cruda("DayAheadPrices")
        # la zona SE3 existe desde noviembre de 2011; antes, Suecia entera y el precio del sistema nórdico
        tramos = [(a["DE"], None, "2025-10-01")] if zona == "DE" else [(a["SE"], None, "2011-01-01"), (a["SYSTEM"], "2010-01-01", "2011-11-01"), (a["SE3"], "2011-11-01", "2025-10-01")]
        h = pd.concat([s[(s.index >= (i or "1990")) & (s.index < f)] for s, i, f in tramos] + [b[zona][b[zona].index >= "2025-10-01"]]).sort_index(kind="stable")
        h = h[~h.index.duplicated(keep="last")]
        g = h.groupby(h.index.to_period("M"))
        return g.mean().clip(lower=1.0), pd.Series(h.index.normalize(), index=h.index).groupby(h.index.to_period("M")).nunique()

    def __call__(self, nombre):
        """Devuelve la señal (nivel mensual) y si cada mes está completo."""
        tipo, *a = nombre.split(":")
        fx = self.divisas()
        if tipo == "fx":
            s = fx[a[0]].dropna()
            return s, pd.Series(True, index=s.index)
        if tipo == "brent":
            n, d = self.brent()
            hay = fx[a[0]].reindex(n.index)
            return (n * hay.ffill()).dropna(), (d >= 18) & hay.notna()
        n, d = self.luz(a[0])
        if len(a) > 1:
            n = (n * (fx[a[1]] / fx["XM"]).reindex(n.index).ffill()).dropna()
        return n, d >= 27


# ---------------------------------------------------------------- modelo
def tabla(indice, senales):
    """Filas mensuales con el cambio del índice, su retardo y el de cada señal (en %, logarítmico)."""
    fin = max([indice.index.max()] + [n.index.max() for n, _ in senales])
    ix = pd.period_range(INICIO - 2, fin, freq="M")
    y = 100 * np.log(indice.reindex(ix)).diff()
    D = pd.DataFrame({"y": y, "y1": y.shift(1)}, index=ix)
    for k, (n, _) in enumerate(senales):
        s = 100 * np.log(n.reindex(ix)).diff()
        D[f"s{k}"], D[f"s{k}_1"] = s, s.shift(1)
    D["completo"] = np.logical_and.reduce([c.reindex(ix).fillna(False).astype(bool) for _, c in senales])
    return D[D.index >= INICIO]


def _x(D, cols):
    return np.column_stack([np.array([[x.month == m for m in range(1, 13)] for x in D.index], float), D.y1.values.astype(float), D[cols].values.astype(float)])


def _pred(tr, fila, cols):
    b = np.linalg.lstsq(_x(tr, cols), tr.y.values, rcond=None)[0]
    return float((_x(fila, cols) @ b)[0])


def columnas(D):
    return [c for c in D if c.startswith("s")]


def fuera_de_muestra(D, minimo=60):
    cols, D = columnas(D), D.dropna(subset=["y", "y1"] + columnas(D))
    f = [(t, D.y[t], _pred(D[D.index < t], D.loc[[t]], []), _pred(D[D.index < t], D.loc[[t]], cols))
         for t in D.index[D.index >= FUERA] if (D.index < t).sum() >= minimo]
    return pd.DataFrame(f, columns=["mes", "y", "f0", "f1"]).set_index("mes")


def mejora(R):
    return 100 * (1 - ((R.y - R.f1) ** 2).sum() / ((R.y - R.f0) ** 2).sum())


def clark_west(R, retardos=3):
    e = ((R.y - R.f0) ** 2 - (R.y - R.f1) ** 2 + (R.f0 - R.f1) ** 2).values
    n, u = len(e), e - e.mean()
    v = u @ u / n + sum(2 * (1 - k / (retardos + 1)) * (u[k:] @ u[:-k]) / n for k in range(1, retardos + 1))
    t = e.mean() / sqrt(v / n)
    return t, .5 * erfc(t / sqrt(2))


def validar(R):
    S = R[(R.index < CHOQUE[0]) | (R.index > CHOQUE[1])]
    t, p = clark_west(R)
    return {"meses": len(R), "mejora": mejora(R), "t": t, "p": p, "hasta_2016": mejora(R[R.index < CORTE]),
            "desde_2017": mejora(R[R.index >= CORTE]), "sin_2022": mejora(S), "p_sin_2022": clark_west(S)[1]}


def estimar(indice, D, R):
    """Meses sin dato oficial y con señales: cambio mensual, rango del 80 % e interanual."""
    cols, tr = columnas(D), D.dropna(subset=["y", "y1"] + columnas(D))
    e = (R.y - R.f1)[R.index >= CORTE]
    lo, hi = np.quantile(e, [.1, .9])
    ult = indice.dropna().index[-1]
    nivel, previo, out = indice[ult], D.y[ult], {}
    for m in [x for x in D.index if x > ult and D.loc[x, cols].notna().all()]:
        fila = D.loc[[m]].assign(y1=previo)
        c, base = _pred(tr, fila, cols), indice.get(m - 12, np.nan)
        nivel *= np.exp(c / 100)
        out[str(m)] = {"cambio": round(c, 1), "rango_80": [round(c + lo, 1), round(c + hi, 1)],
                       "sin_mercado": round(_pred(tr, fila, []), 1), "interanual": round(100 * (nivel / base - 1), 1), "completo": bool(D.completo[m])}
        previo = c
    return out


# ---------------------------------------------------------------- sellos y marcador
def leer_sellos(carpeta=CARPETA):
    out = {}
    for f in sorted(Path(carpeta).glob("*.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        for clave, meses in s["estimaciones"].items():
            for mes, e in meses.items():
                out.setdefault((clave, mes), {**e, "sellado": s["sellado_utc"]})
    return out


def sellables(estimaciones, ahora):
    """Solo el mes recién terminado, con señales completas y antes del día 10: ningún país lo ha publicado aún."""
    if ahora.day > 9:
        return {}
    mes = str(pd.Period(ahora.strftime("%Y-%m"), "M") - 1)
    return {k: {mes: e[mes]} for k, e in estimaciones.items() if mes in e and e[mes]["completo"]}


def sellar(estimaciones, carpeta=CARPETA, ahora=None):
    ahora = ahora or dt.datetime.now(dt.timezone.utc)
    ya = leer_sellos(carpeta)
    nuevas = {k: m for k, m in sellables(estimaciones, ahora).items() if (k, next(iter(m))) not in ya}
    if not nuevas:
        return None
    f = Path(carpeta) / f"{ahora:%Y-%m-%d}.json"
    if f.exists():
        raise FileExistsError(f"{f} ya existe: un sello no se sobrescribe")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"modelo": "precios de fábrica y de importación, cambio mensual en %", "sellado_utc": ahora.isoformat(timespec="seconds"),
                             "estimaciones": nuevas}, ensure_ascii=False, indent=1), encoding="utf-8")
    return f


def anotar(indices, carpeta=CARPETA, archivo=MARCADOR):
    """Compara cada sello con la primera publicación. Lo ya anotado no cambia con las revisiones."""
    archivo = Path(archivo)
    hecho = pd.read_csv(archivo) if archivo.exists() else pd.DataFrame(columns=["serie", "mes"])
    vistos, filas = set(zip(hecho.serie, hecho.mes)), []
    for (k, mes), e in leer_sellos(carpeta).items():
        m, s = pd.Period(mes, "M"), indices.get(k)
        if (k, mes) in vistos or s is None or m not in s.index or not s[m] > 0:
            continue
        real = round(float(100 * np.log(s[m] / s[m - 1])), 1)
        filas.append({"serie": k, "mes": mes, "sellado": e["sellado"][:10], "estimado": e["cambio"], "dato": real, "sin_mercado": e["sin_mercado"],
                      "dentro_del_rango": "sí" if e["rango_80"][0] <= real <= e["rango_80"][1] else "no",
                      "mejor_que_sin_mercado": "sí" if abs(e["cambio"] - real) < abs(e["sin_mercado"] - real) else "no"})
    if filas:
        hecho = pd.concat([hecho, pd.DataFrame(filas)], ignore_index=True) if len(hecho) else pd.DataFrame(filas)
        hecho.to_csv(archivo, index=False)
    return hecho


def main():
    ap = argparse.ArgumentParser(prog="pulso.precios", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ver", action="store_true")
    ap.add_argument("--validar", action="store_true")
    a = ap.parse_args()
    mk, indices, est, hoy, fallos = Mercado(), {}, {}, {}, []
    for k, (nombre, fuente, senales) in MODELOS.items():
        try:
            s = oficial(*fuente)
            D = tabla(s, [mk(x) for x in senales])
        except Exception as e:  # una fuente caída no debe parar a las demás
            print(f"{nombre}: la fuente no responde ({type(e).__name__}: {str(e)[:120]})", flush=True)
            fallos.append(k)
            continue
        R = fuera_de_muestra(D)
        indices[k], est[k] = s, estimar(s, D, R)
        ult = s.dropna().index[-1]
        ofi = [round(float(100 * np.log(s[ult] / s[ult - 1])), 1), round(float(100 * (s[ult] / s[ult - 12] - 1)), 1)]
        hoy[k] = {"nombre": nombre, "ultimo": str(ult), "cambio": ofi[0], "interanual": ofi[1], "estimaciones": est[k]}
        print(f"\n{nombre}. Último dato, {ult}: {ofi[0]:+.1f} % en el mes, {ofi[1]:+.1f} % en un año")
        for m, e in est[k].items():
            print(f"  {m}: {e['cambio']:+.1f} % (rango del 80 %: {e['rango_80'][0]:+.1f} a {e['rango_80'][1]:+.1f}), "
                  f"{e['interanual']:+.1f} % en un año{'' if e['completo'] else ', mes sin cerrar'}")
        if a.validar:
            v = validar(R)
            print(f"  Fuera de muestra, {v['meses']} meses: error {v['mejora']:.0f} % menor (p {v['p']:.4f}); hasta 2016 {v['hasta_2016']:.0f} %, "
                  f"desde 2017 {v['desde_2017']:.0f} %, sin 2022 {v['sin_2022']:.0f} % (p {v['p_sin_2022']:.4f})")
    if not indices:
        raise SystemExit("Ninguna fuente ha respondido")
    if a.ver or a.validar:
        return
    f = sellar(est)
    print(f"\nSello guardado: {f}" if f else "\nNada nuevo que sellar: se sella del día 1 al 9 el mes recién terminado")
    k = anotar(indices)
    print(f"Marcador: {len(k)} resultados")
    from . import estado
    previo = json.loads(estado.ARCHIVO.read_text(encoding="utf-8")).get("precios", {}).get("series", {}) if estado.ARCHIVO.exists() else {}
    sellos = [{"serie": s, "mes": m, **e} for (s, m), e in sorted(leer_sellos().items())]
    estado.guardar("precios", {"series": {k: {**previo, **hoy}[k] for k in MODELOS if k in previo or k in hoy}, "sin_respuesta": fallos, "sellos": sellos, "marcador": k.to_dict("records")})


if __name__ == "__main__":
    main()
