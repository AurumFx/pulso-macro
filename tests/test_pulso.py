"""Pruebas sin red, con datos simulados de respuesta conocida."""
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from pulso import modelo, sellos


def datos(relacion, n=260, semilla=1):
    g = np.random.default_rng(semilla)
    i = pd.period_range("2000-01", periods=n, freq="M")
    c = g.normal(0, 1, n)
    x = pd.DataFrame({k: np.exp(np.cumsum(c + g.normal(0, .3, n)) / 100 + 5) for k in ("KOR", "CHN", "JPN")}, index=i)
    v = pd.Series(100 * np.exp(np.cumsum(relacion * c + g.normal(0, .5, n)) / 100), index=i)
    return v.iloc[:-2], x


def test_encuentra_una_relacion_que_existe():
    v = modelo.validar(modelo.fuera_de_muestra(*datos(.8)))
    assert v["aprobado"] and v["mejora"] > 40


def test_no_aprueba_ruido():
    assert sum(modelo.validar(modelo.fuera_de_muestra(*datos(0, semilla=s)))["aprobado"] for s in range(20)) == 0


def test_no_mira_el_futuro():
    v, x = datos(.8)
    R = modelo.fuera_de_muestra(v, x)
    m = R.index[60]
    v2, x2 = v.copy(), x.copy()
    v2[v2.index > m - 2] *= 3          # cambiar lo que aún no se había publicado
    x2[x2.index > m] *= 3
    assert modelo.fuera_de_muestra(v2, x2).f1[m] == pytest.approx(R.f1[m])


def test_estima_solo_los_meses_sin_dato():
    v, x = datos(.8)
    e = modelo.estimaciones(v, modelo.fuera_de_muestra(v, x))
    assert list(e) == [str(v.index[-1] + 1), str(v.index[-1] + 2)]
    assert all(q["rango_80"][0] < q["indice"] < q["rango_80"][1] for q in e.values())


def test_un_sello_no_se_cambia_y_el_marcador_no_se_reescribe(tmp_path):
    v, x = datos(.8)
    e = modelo.estimaciones(v, modelo.fuera_de_muestra(v, x))
    c, k = tmp_path / "sellos", tmp_path / "marcador.csv"
    f = sellos.sellar(v, e, c, dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc))
    antes = f.read_bytes()
    assert sellos.sellar(v, {m: {**q, "indice": 0} for m, q in e.items()}, c) is None
    assert f.read_bytes() == antes
    m = pd.Period(next(iter(e)), "M")
    v1 = v.copy(); v1[m] = e[str(m)]["indice"]
    r = sellos.marcador(v1, c, k)
    assert len(r) == 1 and r.dentro_del_rango[0] == "sí" and abs(r.error[0]) <= .1
    v1[m] *= 1.1                        # una revisión posterior no cambia lo ya anotado
    assert sellos.marcador(v1, c, k).indice_dato[0] == r.indice_dato[0]


def test_el_primer_sello_sigue_intacto():
    s = json.load(open("sellos/2026-12-22.json", encoding="utf-8"))
    assert s["estimaciones"]["2026-10"]["indice"] == 120.4 and s["estimaciones"]["2026-11"]["indice"] == 121.0


def test_estado_para_la_web(tmp_path):
    from pulso import estado
    v, x = datos(.8)
    R, f = modelo.fuera_de_muestra(v, x), tmp_path / "estado.json"
    e = modelo.estimaciones(v, R)
    sellos.sellar(v, e, tmp_path / "s", dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc))
    m = pd.Period(next(iter(e)), "M")
    v[m] = e[str(m)]["indice"]
    k = sellos.marcador(v, tmp_path / "s", tmp_path / "m.csv")
    d = estado.comercio(v, R, sellos.leer(tmp_path / "s"), k)
    assert estado.guardar("comercio", d, f) and not estado.guardar("comercio", d, f)
    s = json.loads(f.read_text())["comercio"]["sellos"]
    assert s[0]["dentro"] == "sí" and "dato" not in s[1]


def test_encuentra_la_edicion_aunque_cambie_el_nombre():
    from pulso import fuentes
    html = ('<a href="/en/world-trade-monitor/cpb-wereldhandelsmonitor-october-2026">x</a>'
            '<a href="/en/world-trade-monitor/cpb-world-trade-monitor-september-2026">y</a>')
    e = fuentes._ediciones(html)
    assert max(e) == pd.Period("2026-10", "M") and "wereldhandelsmonitor" in e[max(e)]
