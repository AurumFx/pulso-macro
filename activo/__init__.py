"""Panel de un activo: resume en una lámina el historial de precios que le des."""
import numpy as np
import pandas as pd

NOMBRES = {"fecha": ("date", "fecha", "time", "datetime", "timestamp"), "alto": ("high", "alto", "max", "máximo", "maximo"),
           "bajo": ("low", "bajo", "min", "mínimo", "minimo"), "cierre": ("close", "cierre", "precio", "price", "último", "ultimo", "adj close")}


def leer(ruta):
    """CSV diario de TradingView, MT5, Yahoo o Excel en español (punto y coma, coma decimal)."""
    with open(ruta, encoding="utf-8-sig") as f:
        cabeza = f.readline()
    sep = max(";\t,", key=cabeza.count)
    d = pd.read_csv(ruta, sep=sep, dtype=str, encoding="utf-8-sig")
    d.columns = [c.strip("<> ").lower() for c in d.columns]
    col = {k: next((c for c in v if c in d.columns), None) for k, v in NOMBRES.items()}
    if not col["fecha"] or not col["cierre"]:
        raise ValueError(f"hacen falta una columna de fecha y otra de cierre; hay: {', '.join(d.columns)}")
    if sep != "," and d[col["cierre"]].str.contains(",").any():
        d = d.apply(lambda s: s if s.name == col["fecha"] else s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    f = d[col["fecha"]]
    i = pd.to_datetime(f.astype(float), unit="s") if f.str.fullmatch(r"\d{9,10}").all() else pd.to_datetime(f, dayfirst=bool(f.str.match(r"\d{1,2}[/.-]").all()))
    x = pd.DataFrame({k: pd.to_numeric(d[c], errors="coerce").values for k, c in col.items() if k != "fecha" and c}, index=pd.DatetimeIndex(i))
    x = x[x.cierre > 0].sort_index()
    return x[~x.index.duplicated(keep="last")]


def resumen(x):
    """Cifras del activo. Necesita unos 260 días de historia."""
    c = x.cierre
    if len(c) < 260:
        raise ValueError(f"hacen falta al menos 260 días de precios; hay {len(c)}")
    anio = 365.25 * (len(c) - 1) / (c.index[-1] - c.index[0]).days          # días de mercado por año, según el archivo
    r = np.log(c).diff().dropna()
    vol = r.rolling(20).std() * np.sqrt(anio) * 100
    caida = 100 * (c / c.cummax() - 1)
    peor = np.sort(100 * (np.exp(r) - 1))
    media = c.rolling(200).mean()
    out = {"precio": c.iloc[-1], "sobre_media_200": 100 * (c.iloc[-1] / media.iloc[-1] - 1), "un_año": 100 * (c.iloc[-1] / c.asof(c.index[-1] - pd.DateOffset(years=1)) - 1),
           "vol_20": vol.iloc[-1], "vol_puesto": 100 * (vol.dropna().iloc[-252:] <= vol.iloc[-1]).mean(), "caida_actual": caida.iloc[-1], "caida_maxima": caida.min(),
           "dia_malo": np.quantile(peor, .05), "dia_malo_medio": peor[peor <= np.quantile(peor, .05)].mean(), "peor_dia": peor[0]}
    if {"alto", "bajo"} <= set(x):
        out["rango_20"] = (x.alto - x.bajo).iloc[-20:].mean()
    return out, {"media": media, "vol": vol, "caida": caida, "r": 100 * (np.exp(r) - 1)}
