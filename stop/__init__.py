"""¿Aguanta tu stop?: con qué probabilidad un dato de EE. UU. salta un stop, según lo que pasó otras veces."""
import json
from pathlib import Path

import numpy as np

TABLAS = Path(__file__).with_name("tablas.json")
PIP = {"EURUSD": .0001, "GBPUSD": .0001, "USDJPY": .01, "XAUUSD": 1.0}


def cargar(ruta=TABLAS):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def probabilidad(t, mercado, dato, stop, rango):
    """Probabilidad (0 a 1) con dato y a la misma hora sin dato. Stop y rango diario medio, en la misma unidad."""
    if stop <= 0 or rango <= 0:
        raise ValueError("el stop y el rango tienen que ser mayores que cero")
    m, q = t["mercados"][mercado][dato], stop / rango
    return tuple(float(np.interp(q, t["rejilla"], m[k], right=0.0)) for k in ("con_dato", "normal"))


def stop_para(t, mercado, dato, prob, rango):
    """El stop con el que, según el pasado, salta con esa probabilidad."""
    c = np.array(t["mercados"][mercado][dato]["con_dato"])
    return float(np.interp(-prob, -c, t["rejilla"])) * rango
