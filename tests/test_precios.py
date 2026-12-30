"""Pruebas sin red del módulo de precios."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from pulso import precios as P

UTC = dt.timezone.utc


def datos(beta, n=310, semilla=1):
    g = np.random.default_rng(semilla)
    i = pd.period_range("2000-11", periods=n, freq="M")
    s = g.normal(0, 8, n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = .1 + .15 * np.sin(2 * np.pi * t / 12) + .2 * y[t - 1] + beta * s[t] + g.normal(0, .3)
    nivel = pd.Series(50 * np.exp(np.cumsum(s) / 100), index=i)
    return pd.Series(100 * np.exp(np.cumsum(y) / 100), index=i).iloc[:-2], [(nivel, pd.Series(True, index=i))]


def test_ve_una_relacion_real_y_no_inventa():
    si, no = (P.validar(P.fuera_de_muestra(P.tabla(*datos(b)))) for b in (.05, 0))
    assert si["mejora"] > 30 and si["p"] < .01
    assert no["mejora"] < 5


def test_no_mira_el_futuro():
    y, s = datos(.05)
    R = P.fuera_de_muestra(P.tabla(y, s))
    m = R.index[50]
    y2 = y.copy()
    y2[y2.index > m] *= 2
    assert P.fuera_de_muestra(P.tabla(y2, s)).f1[m] == pytest.approx(R.f1[m])


def estim(y, s):
    D = P.tabla(y, s)
    return P.estimar(y, D, P.fuera_de_muestra(D))


def test_estima_los_dos_meses_sin_dato():
    y, s = datos(.05)
    e = estim(y, s)
    assert list(e) == [str(y.index[-1] + 1), str(y.index[-1] + 2)]
    assert all(q["rango_80"][0] <= q["cambio"] <= q["rango_80"][1] for q in e.values())


def test_solo_sella_el_mes_cerrado_y_antes_del_dia_10(tmp_path):
    y, s = datos(.05)
    e = {"x": estim(y, s)}
    ult = y.index[-1] + 2
    sig = (ult + 1).to_timestamp()
    pronto, tarde = (dt.datetime(sig.year, sig.month, d, tzinfo=UTC) for d in (6, 12))
    assert P.sellar(e, tmp_path / "s", tarde) is None
    f = P.sellar(e, tmp_path / "s", pronto)
    assert list(P.leer_sellos(tmp_path / "s")) == [("x", str(ult))]
    antes = f.read_bytes()
    assert P.sellar(e, tmp_path / "s", pronto) is None and f.read_bytes() == antes
    e["x"][str(ult)]["completo"] = False
    assert P.sellar(e, tmp_path / "otro", pronto) is None


def test_el_marcador_guarda_la_primera_publicacion(tmp_path):
    y, s = datos(.05)
    ult = y.index[-1] + 2
    sig = (ult + 1).to_timestamp()
    P.sellar({"x": estim(y, s)}, tmp_path / "s", dt.datetime(sig.year, sig.month, 5, tzinfo=UTC))
    y2 = y.reindex(pd.period_range(y.index[0], ult, freq="M")).ffill()
    y2[ult] *= 1.02
    k = P.anotar({"x": y2}, tmp_path / "s", tmp_path / "m.csv")
    assert len(k) == 1 and k.dato[0] == 2.0
    y2[ult] *= 1.1
    assert P.anotar({"x": y2}, tmp_path / "s", tmp_path / "m.csv").dato[0] == 2.0


def test_si_cae_el_bpi_las_divisas_salen_del_bce(monkeypatch):
    class R:
        text = "TIME_PERIOD,CURRENCY,OBS_VALUE\n" + "".join(f"{m},{c},{v}\n" for m in ("1999-01", "1999-02") for c, v in (("USD", 1.25), ("SEK", 10), ("CAD", 2), ("JPY", 125)))

    def baja(url, cuerpo=None):
        if "stats.bis.org" in url:
            raise OSError("503")
        return R()
    monkeypatch.setattr(P, "_bajar", baja)
    d = P.Mercado().divisas()
    assert [str(i) for i in d.index] == ["1999-01", "1999-02"]
    assert list(d.iloc[0][["XM", "SE", "CA", "JP"]]) == [0.8, 8.0, 1.6, 100.0]
