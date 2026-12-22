"""Sellos: cada mes se estima una sola vez, antes del dato, y no se vuelve a tocar."""
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

CARPETA = Path("sellos")


def leer(carpeta=CARPETA):
    """{mes: estimación}, con la fecha y el archivo de su sello. Si un mes se repite, vale el primero."""
    out = {}
    for f in sorted(Path(carpeta).glob("*.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        for mes, e in s["estimaciones"].items():
            out.setdefault(mes, {**e, "sellado": s["sellado_utc"], "archivo": f.name})
    return out


def sellar(comercio, nuevas, carpeta=CARPETA, ahora=None):
    """Guarda las estimaciones de meses sin sellar. Devuelve el archivo, o None si no hay nada nuevo."""
    ya = leer(carpeta)
    nuevas = {m: e for m, e in nuevas.items() if m not in ya}
    if not nuevas:
        return None
    ahora = ahora or dt.datetime.now(dt.timezone.utc)
    f = Path(carpeta) / f"{ahora:%Y-%m-%d}.json"
    if f.exists():
        raise FileExistsError(f"{f} ya existe: un sello no se sobrescribe")
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps({
        "modelo": "comercio mundial (volumen, CPB, 2021=100)", "sellado_utc": ahora.isoformat(timespec="seconds"),
        "ultimo_dato": {str(comercio.index[-1]): round(float(comercio.iloc[-1]), 1)}, "estimaciones": nuevas},
        ensure_ascii=False, indent=1), encoding="utf-8")
    return f


def marcador(comercio, carpeta=CARPETA, archivo="marcador.csv"):
    """Compara cada sello con la primera publicación del dato. Lo ya anotado no se recalcula con revisiones."""
    archivo = Path(archivo)
    hecho = pd.read_csv(archivo, dtype={"mes": str}) if archivo.exists() else pd.DataFrame(columns=["mes"])
    filas = []
    for mes, e in leer(carpeta).items():
        m = pd.Period(mes, "M")
        if mes in set(hecho.mes) or m not in comercio.index:
            continue
        base = e["indice"] / np.exp(e["cambio_2m_pct"] / 100)
        real = 100 * np.log(comercio[m] / comercio[m - 2])
        lo, hi = (100 * np.log(x / base) for x in e["rango_80"])
        filas.append({"mes": mes, "sellado": e["sellado"][:10], "estimado_2m": e["cambio_2m_pct"], "dato_2m": round(real, 1),
                      "error": round(e["cambio_2m_pct"] - real, 1), "indice_estimado": e["indice"],
                      "indice_dato": round(float(comercio[m]), 1), "dentro_del_rango": "sí" if lo <= real <= hi else "no",
                      "acierta_signo": "sí" if (real > 0) == (e["cambio_2m_pct"] > 0) else "no"})
    if filas:
        nuevo = pd.DataFrame(filas)
        hecho = pd.concat([hecho, nuevo], ignore_index=True) if len(hecho) else nuevo
        hecho.to_csv(archivo, index=False)
    return hecho
