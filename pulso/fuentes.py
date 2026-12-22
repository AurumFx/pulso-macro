"""Descarga de datos oficiales, sin claves. El repositorio no guarda datos de terceros: los baja cada vez."""
import io
import re
import urllib.error
import urllib.request

import pandas as pd

CPB = "https://www.cpb.nl"
OCDE = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_KEI@DF_KEI,4.0/"
        "KOR+CHN+JPN.M.EX.USD....?startPeriod=1999-01&format=csvfile")
MESES = ("january february march april may june july august september october november december").split()


def _bajar(url):
    pet = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (pulso-macro)"})
    with urllib.request.urlopen(pet, timeout=120) as r:
        return r.read()


def leer_exportaciones(texto):
    """Exportaciones de Corea, China y Japón en dólares, sin estacionalidad (una columna por país)."""
    d = pd.read_csv(io.BytesIO(texto) if isinstance(texto, bytes) else texto)
    p = d.pivot(index="TIME_PERIOD", columns="REF_AREA", values="OBS_VALUE").astype(float)
    p.index = pd.PeriodIndex(p.index, freq="M")
    faltan = {"KOR", "CHN", "JPN"} - set(p.columns)
    if faltan:
        raise ValueError(f"la OCDE no ha devuelto: {', '.join(sorted(faltan))}")
    return p.sort_index()


def leer_cpb(contenido):
    """Volumen de comercio mundial del CPB (2021 = 100)."""
    d = pd.read_excel(io.BytesIO(contenido) if isinstance(contenido, bytes) else contenido,
                      sheet_name="trade_out", header=None, engine="calamine")
    meses = pd.PeriodIndex([str(x).replace("m", "-") for x in d.iloc[3, 5:]], freq="M")
    fila = d.set_index(2).loc["tgz_w1_qnmi_sn"].iloc[4:]
    return pd.Series(fila.astype(float).values, index=meses, name="comercio").dropna()


def exportaciones():
    return leer_exportaciones(_bajar(OCDE))


def comercio(hoy=None, guardar=None):
    """Busca la última edición publicada del World Trade Monitor, hacia atrás desde hoy. Con `guardar`, deja el Excel en esa ruta."""
    m = pd.Period(hoy or pd.Timestamp.now(), "M")
    for k in range(1, 7):
        q = m - k
        nombre = f"cpb-world-trade-monitor-{MESES[q.month - 1]}-{q.year}"
        try:
            html = _bajar(f"{CPB}/en/world-trade-monitor/{nombre}").decode("utf-8", "ignore")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                continue
            raise
        enlace = re.search(r'href="([^"]+\.xlsx)"', html)
        if enlace:
            u = enlace.group(1)
            contenido = _bajar(u if u.startswith("http") else CPB + u)
            if guardar:
                with open(guardar, "wb") as f:
                    f.write(contenido)
            return leer_cpb(contenido)
    raise RuntimeError("no encuentro el Excel del CPB: puede que haya cambiado la dirección")
