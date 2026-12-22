"""Pruebas sin red de ¿Aguanta tu stop? y del panel de un activo."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

import activo
import stop
from stop import tablas


def test_las_tablas_tienen_sentido():
    t = stop.cargar()
    assert set(t["mercados"]) == set(stop.PIP)
    for m in t["mercados"].values():
        for d in ("empleo", "ipc", "fed"):
            for c in ("con_dato", "normal"):
                assert m[d][c][0] > .9 and np.all(np.diff(m[d][c]) <= 0)
            assert m[d]["con_dato"][10] > m[d]["normal"][10] and m[d]["publicaciones"] >= 80


def test_mas_stop_menos_probabilidad_y_la_inversa_cuadra():
    t = stop.cargar()
    p = [stop.probabilidad(t, "EURUSD", "empleo", s, 70)[0] for s in (10, 20, 40, 80)]
    assert p == sorted(p, reverse=True)
    s = stop.stop_para(t, "EURUSD", "empleo", .25, 70)
    assert stop.probabilidad(t, "EURUSD", "empleo", s, 70)[0] == pytest.approx(.25, abs=.01)
    with pytest.raises(ValueError):
        stop.probabilidad(t, "EURUSD", "empleo", 0, 70)


def test_mide_el_salto_del_minuto_del_dato(tmp_path):
    i = pd.date_range("2025-01-01 17:00", "2025-03-01", freq="min")
    i = i[i.dayofweek < 5]
    p = 1.1 + .003 * np.sin(np.arange(len(i)) / 200)
    v = pd.DataFrame({"o": p, "h": p, "l": p, "c": p}, index=i)
    d = dt.date(2025, 2, 12)
    v.loc[pd.Timestamp(f"{d} 08:30"), "l"] -= .01
    z, r = tablas.recorridos(v, {"empleo": {d}, "ipc": set(), "fed": set()})
    q = z[(z.fecha == d) & (z.hora == "08:30")].iloc[0]
    assert q.largo * r[d] == pytest.approx(.01, abs=.001) and q.corto < .3
    # y el mismo resultado leyendo un archivo de MT5 en hora de Atenas
    a = v.copy()
    a.index = a.index.tz_localize("America/New_York").tz_convert("Europe/Athens").tz_localize(None)
    f = tmp_path / "m1.csv"
    pd.DataFrame({"<DATE>": a.index.strftime("%Y.%m.%d"), "<TIME>": a.index.strftime("%H:%M:%S"), "<OPEN>": a.o.values, "<HIGH>": a.h.values,
                  "<LOW>": a.l.values, "<CLOSE>": a.c.values}).to_csv(f, sep="\t", index=False)
    z2, _ = tablas.recorridos(tablas.leer_mt5(f), {"empleo": {d}, "ipc": set(), "fed": set()})
    assert z2[(z2.fecha == d) & (z2.hora == "08:30")].iloc[0].largo == pytest.approx(q.largo)


def test_el_panel_lee_formatos_distintos(tmp_path):
    i = pd.bdate_range("2024-01-01", periods=400)
    p = 1000 + np.arange(400.)
    p[-1] = p[-2] * .9
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    pd.DataFrame({"time": i.astype("datetime64[s]").astype("int64"), "high": p + 5, "low": p - 5, "close": p}).to_csv(a, index=False)
    b.write_text("Fecha;Cierre\n" + "\n".join(f"{d:%d/%m/%Y};{v:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".") for d, v in zip(i, p)), encoding="utf-8")
    x, y = activo.leer(a), activo.leer(b)
    assert np.allclose(x.cierre, y.cierre, atol=.01) and list(x.index) == list(y.index)
    k, _ = activo.resumen(x)
    assert k["rango_20"] == pytest.approx(10) and k["peor_dia"] == pytest.approx(-10) and k["caida_actual"] == pytest.approx(-10)
    with pytest.raises(ValueError):
        activo.resumen(x.iloc[:50])
