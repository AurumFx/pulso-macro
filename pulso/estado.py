"""estado.json: lo que lee la web. El robot lo actualiza después de cada ejecución."""
import datetime as dt
import json
from pathlib import Path

import pandas as pd

ARCHIVO = Path("estado.json")


def guardar(seccion, datos, archivo=ARCHIVO):
    """Cambia una sección y deja las demás como estaban. No toca el archivo si no hay nada nuevo."""
    archivo = Path(archivo)
    e = json.loads(archivo.read_text(encoding="utf-8")) if archivo.exists() else {}
    if {k: v for k, v in e.get(seccion, {}).items() if k != "calculado"} == json.loads(json.dumps(datos)):
        return False
    e[seccion] = {"calculado": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"), **datos}
    archivo.write_text(json.dumps(e, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return True


def comercio(serie, R, sellos, marcador):
    hecho = {} if not len(marcador) else marcador.set_index("mes").to_dict("index")
    f = lambda x: None if pd.isna(x) else round(float(x), 1)
    nivel, cambio = serie[serie.index >= "2022-01"], R[R.index >= "2024-01"].dropna(subset=["y"])
    return {"ultimo": str(serie.index[-1]), "nivel": [f(x) for x in nivel], "cambio": [[f(a), f(b)] for a, b in zip(cambio.y, cambio.f1)],
            "sellos": [{"mes": m, "indice": e["indice"], "rango": e["rango_80"], "interanual": e["interanual_pct"], "sellado": e["sellado"][:10],
                        **({"dato": f(hecho[m]["indice_dato"]), "dentro": hecho[m]["dentro_del_rango"], "signo": hecho[m]["acierta_signo"]} if m in hecho else {})}
                       for m, e in sorted(sellos.items())]}
