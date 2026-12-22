"""Comercio mundial un mes antes del dato oficial.

Objetivo:   cambio en dos meses del volumen de comercio mundial, 100·ln(V_m / V_m-2).
Referencia: solo la historia del propio dato (dos retardos conocidos).
Modelo:     referencia + cambio de las exportaciones de Corea, China y Japón.
Cada estimación usa solo objetivos ya publicados en ese momento (ventana creciente).
"""
from math import erfc, sqrt

import numpy as np
import pandas as pd

INICIO, MINIMO = pd.Period("2008-01", "M"), 60
REF, SEN = ["y1", "y2"], ["s", "s1"]


def tabla(comercio, export):
    x = 100 * np.log(export[["KOR", "CHN", "JPN"]]).mean(axis=1, skipna=False)
    v = 100 * np.log(comercio)
    v = v.reindex(v.index.union(x.index))
    x = x.reindex(v.index)
    return pd.DataFrame({
        "y": v - v.shift(2),
        "y1": v.shift(2) - v.shift(3), "y2": v.shift(3) - v.shift(4),
        "s": x - x.shift(2), "s1": x.shift(2) - x.shift(3)})


def _ajustar(tr, cols, fila):
    A = np.column_stack([np.ones(len(tr)), tr[cols]])
    b = np.linalg.lstsq(A, tr["y"].values, rcond=None)[0]
    return float(b[0] + fila[cols].values @ b[1:])


def fuera_de_muestra(comercio, export, inicio=INICIO, minimo=MINIMO):
    """Una fila por mes: dato (y), referencia (f0) y modelo (f1). Los meses sin dato salen con y vacío."""
    D = tabla(comercio, export)
    completos, filas = D.dropna(), []
    for m in D[REF + SEN].dropna().index:
        tr = completos[completos.index <= m - 2]
        if m < inicio or len(tr) < minimo:
            continue
        filas.append((m, D.at[m, "y"], _ajustar(tr, REF, D.loc[m]), _ajustar(tr, REF + SEN, D.loc[m])))
    return pd.DataFrame(filas, columns=["mes", "y", "f0", "f1"]).set_index("mes")


def crisis(i):
    p = lambda a: pd.Period(a, "M")
    return ((i >= p("2008-09")) & (i <= p("2009-06"))) | ((i >= p("2020-03")) & (i <= p("2021-06")))


def mejora(R):
    return 100 * (1 - ((R.y - R.f1) ** 2).sum() / ((R.y - R.f0) ** 2).sum())


def clark_west(R, retardos=3):
    f = ((R.y - R.f0) ** 2 - ((R.y - R.f1) ** 2 - (R.f0 - R.f1) ** 2)).values
    e, n = f - f.mean(), len(f)
    v = e @ e / n + 2 * sum((1 - k / (retardos + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, retardos + 1))
    t = f.mean() / sqrt(v / n)
    return t, 0.5 * erfc(t / sqrt(2))


def validar(R):
    """Aplica las reglas A, B y C, escritas antes de ver resultados (docs/REGLAS.md)."""
    R = R.dropna()
    t, p = clark_west(R)
    corte = R.index[len(R) // 2]
    m1, m2 = mejora(R[R.index < corte]), mejora(R[R.index >= corte])
    S = R[~crisis(R.index)]
    _, ps = clark_west(S)
    A, B, C = mejora(R) >= 10 and p < .05, min(m1, m2) > 0, mejora(S) > 0 and ps < .05
    rmse = lambda f, Q: float(np.sqrt(((Q.y - f) ** 2).mean()))
    U = R[R.index >= pd.Period("2022-01", "M")]
    return {"meses": len(R), "mejora": mejora(R), "t": t, "p": p, "mitad_1": m1, "mitad_2": m2,
            "sin_crisis": mejora(S), "acierta_signo": float(((R.f1 > 0) == (R.y > 0)).mean() * 100),
            "error_2022": rmse(U.f1, U) if len(U) else np.nan, "error_no_cambia_2022": rmse(0, U) if len(U) else np.nan,
            "aprobado": bool(A and B and C)}


def estimaciones(comercio, R):
    """Meses que aún no tienen dato oficial, con su rango del 80 % (error histórico del modelo)."""
    q = float((R.y - R.f1).dropna().abs().quantile(.8))
    out = {}
    for m, g in R.f1[R.y.isna()].items():
        if m - 2 not in comercio.index:
            continue
        nivel = lambda c: round(float(comercio[m - 2] * np.exp(c / 100)), 1)
        out[str(m)] = {"indice": nivel(g), "rango_80": [nivel(g - q), nivel(g + q)], "cambio_2m_pct": round(float(g), 1),
                       "interanual_pct": round(100 * (nivel(g) / comercio[m - 12] - 1), 1)}
    return out
