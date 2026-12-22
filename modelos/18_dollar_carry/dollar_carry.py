"""
AURUM · Modelo 18 · Dollar carry
================================
Lustig, Roussanov y Verdelhan (2014), "Countercyclical currency risk premia",
Journal of Financial Economics 111(3).

La idea
-------
El carry clasico (carry_g10_quant.py) compra las divisas de tipo alto y vende
las de tipo bajo: no toma partido por el dolar. El DOLLAR CARRY hace lo
contrario: compra o vende TODA la cesta G10 contra el dolar a la vez.
    Si el tipo medio del G10 > tipo de EE. UU.  ->  largo cesta, corto USD
    Si el tipo medio del G10 < tipo de EE. UU.  ->  corto cesta, largo USD
La señal es el "descuento a plazo medio" (diferencial medio de tipos frente al
USD). Segun el paper, gana con un Sharpe parecido al del carry clasico y casi
sin correlacion con el.

REGLAS DE APROBADO (fijadas ANTES de ver ningun resultado)
---------------------------------------------------------
 A. Toda la muestra, con costes: t >= 2.
 B. Desde 2013 (fuera de muestra, nada se ajusta con esos datos): Sharpe > 0.
 C. Placebo (la misma señal desplazada en el tiempo al azar, 2.000 veces):
    p < 0,05.
 D. Robustez: Sharpe > 0 en al menos el 80 % de las variantes
    (retardo 0/1/2 meses, banda neutral 0 / 0,25 / 0,5 pp, quitar cada divisa).
 Si falla A, B o C, el modelo NO pasa. D solo matiza.

Version principal (no se cambia despues de ver datos): señal con 1 mes de
retardo, sin banda neutral, cesta de las 9 divisas a partes iguales, coste
0,03 % por unidad de giro.

Datos: BIS (tipos oficiales y cambios a fin de mes, gratis y sin clave).
Uso:
    python3 dollar_carry.py             # informe + panel (dollar_carry.png)
    python3 dollar_carry.py --test      # comprueba la mecanica con datos inventados
    python3 dollar_carry.py --sin-ventana
Requisitos: pandas, numpy, matplotlib (certifi recomendado).
Contenido educativo, no es asesoramiento.
"""

import argparse
import hashlib
import io
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

_v = tuple(int(x) for x in pd.__version__.split(".")[:2])
FIN_MES = "ME" if _v >= (2, 2) else "M"
CACHE = "datos_cache"
DIVISAS = ["EUR", "JPY", "GBP", "CHF", "CAD", "AUD", "NZD", "SEK", "NOK"]
AREA = {"USD": "US", "EUR": "XM", "JPY": "JP", "GBP": "GB", "CHF": "CH", "CAD": "CA",
        "AUD": "AU", "NZD": "NZ", "SEK": "SE", "NOK": "NO"}
CORTE = "2013-01-01"
COSTE = 0.03          # % por unidad de giro
MIN_DIVISAS = 5       # minimo de divisas con dato para calcular la señal


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def _ssl():
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def bis(path):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, hashlib.md5(path.encode()).hexdigest()[:12] + ".csv")
    if os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400:
        texto = open(f, encoding="utf-8").read()
    else:
        req = urllib.request.Request(f"https://stats.bis.org/api/v1/data/{path}&format=csv",
                                     headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)"})
        with urllib.request.urlopen(req, timeout=150, context=_ssl()) as r:
            texto = r.read().decode("utf-8")
        open(f, "w", encoding="utf-8").write(texto)
    return pd.read_csv(io.StringIO(texto))


def cargar():
    areas = "+".join(AREA.values()) + "+DE"
    t = bis(f"WS_CBPOL/M.{areas}?startPeriod=1970-01")
    t = t.pivot(index="TIME_PERIOD", columns="REF_AREA", values="OBS_VALUE")
    t.index = pd.to_datetime(t.index) + pd.offsets.MonthEnd(0)
    t["XM"] = t["XM"].combine_first(t["DE"].where(t.index < "1999-01-01"))  # antes del euro: Alemania
    tipos = pd.DataFrame({d: t[a] for d, a in AREA.items()}).ffill(limit=2) / 100
    a2 = "+".join(AREA[d] for d in DIVISAS)
    m = bis(f"WS_XRU/M.{a2}.{'+'.join(DIVISAS)}.E?startPeriod=1970-01")
    m = m.pivot(index="TIME_PERIOD", columns="CURRENCY", values="OBS_VALUE")
    m.index = pd.to_datetime(m.index) + pd.offsets.MonthEnd(0)
    usd_por = 1 / m[DIVISAS]            # USD por unidad de divisa: sube = la divisa se aprecia
    return tipos.reindex(usd_por.index).ffill(limit=2), usd_por


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
def componentes(tipos, usd_por, divisas=DIVISAS):
    """Rendimiento del mes t+1 de estar largo en cada divisa frente al USD (se apunta en t+1)."""
    dif = tipos[divisas].sub(tipos["USD"], axis=0)
    fx = usd_por[divisas].pct_change()                  # movimiento del cambio de t-1 a t
    interes = dif.shift(1) / 12                         # diferencial cobrado durante el mes
    largo = (fx + interes).where(fx.notna() & interes.notna())
    return dif, largo, fx, interes


def dollar_carry(tipos, usd_por, divisas=DIVISAS, retardo=1, banda=0.0, coste=COSTE):
    """Señal en t con datos de t-retardo; rendimiento apuntado en t+1."""
    dif, largo, fx, interes = componentes(tipos, usd_por, divisas)
    n = dif.notna().sum(axis=1)
    afd = dif.mean(axis=1).where(n >= min(MIN_DIVISAS, len(divisas)))   # descuento a plazo medio
    señal = np.sign(afd).where(afd.abs() > banda, 0.0).where(afd.notna())
    señal = señal.shift(retardo)                        # se conoce con retardo
    pos = señal.shift(1)                                # posicion durante el mes siguiente
    cesta = largo.mean(axis=1)
    bruto = pos * cesta
    giro = pos.diff().abs().fillna(pos.abs())
    neto = bruto - giro * coste / 100
    out = pd.DataFrame({"neto": neto, "pos": pos, "cesta": cesta,
                        "parte_tipos": pos * interes.mean(axis=1), "parte_fx": pos * fx.mean(axis=1),
                        "afd": afd})
    return out[out["pos"].notna() & out["cesta"].notna()]


def carry_clasico(tipos, usd_por, n=3, coste=COSTE):
    """Largo las N de tipo mas alto, corto las N mas bajo (para medir la correlacion)."""
    dif, largo, _, _ = componentes(tipos, usd_por)
    s = dif.shift(1)                                    # mismo retardo que la version principal
    w = pd.DataFrame(0.0, index=s.index, columns=DIVISAS)
    for f, fila in s.iterrows():
        fila = fila.dropna()
        if len(fila) >= 2 * n:
            o = fila.sort_values()
            w.loc[f, o.index[-n:]] = 1 / n
            w.loc[f, o.index[:n]] = -1 / n
    w = w.shift(1)
    r = (w * largo).sum(axis=1, min_count=1) - w.diff().abs().sum(axis=1) * coste / 100
    return r.where(w.abs().sum(axis=1) > 0).dropna()


def metricas(r):
    r = r.dropna()
    if len(r) < 12 or r.std() == 0:
        return {}
    c = (1 + r).cumprod()
    return {"meses": len(r), "anual_%": ((c.iloc[-1]) ** (12 / len(r)) - 1) * 100,
            "vol_%": r.std() * np.sqrt(12) * 100, "sharpe": r.mean() / r.std() * np.sqrt(12),
            "t": r.mean() / r.std() * np.sqrt(len(r)), "asimetria": r.skew(),
            "caida_max_%": (c / c.cummax() - 1).min() * 100, "meses_+_%": (r > 0).mean() * 100}


def sharpe(r):
    r = r.dropna()
    return r.mean() / r.std() * np.sqrt(12) if len(r) > 12 and r.std() > 0 else np.nan


def placebo(base, veces=2000, semilla=7):
    """Desplaza la serie de posiciones al azar (conserva su persistencia y su % largo/corto)."""
    rng = np.random.default_rng(semilla)
    pos, cesta = base["pos"].values, base["cesta"].values
    real = sharpe(base["neto"])
    n = len(pos)
    sims = []
    for _ in range(veces):
        k = rng.integers(12, n - 12)
        p = np.roll(pos, k)
        giro = np.abs(np.diff(p, prepend=p[0]))
        sims.append(sharpe(pd.Series(p * cesta - giro * COSTE / 100)))
    sims = np.array(sims)
    return real, sims, (np.sum(sims >= real) + 1) / (veces + 1)


def variantes(tipos, usd_por):
    filas = []
    for ret in (0, 1, 2):
        for banda in (0.0, 0.0025, 0.005):
            r = dollar_carry(tipos, usd_por, retardo=ret, banda=banda)["neto"]
            filas.append({"variante": f"retardo {ret} · banda {banda*100:.2f} pp", "sharpe": sharpe(r),
                          "sharpe_desde_2013": sharpe(r[r.index >= CORTE])})
    for d in DIVISAS:
        resto = [x for x in DIVISAS if x != d]
        r = dollar_carry(tipos, usd_por, divisas=resto)["neto"]
        filas.append({"variante": f"sin {d}", "sharpe": sharpe(r), "sharpe_desde_2013": sharpe(r[r.index >= CORTE])})
    return pd.DataFrame(filas).set_index("variante")


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def informe(tipos, usd_por):
    base = dollar_carry(tipos, usd_por)
    r = base["neto"]
    hml = carry_clasico(tipos, usd_por)
    tramos = {"Todo": r, "Hasta 2012": r[r.index < CORTE], "Desde 2013": r[r.index >= CORTE]}

    print("\n" + "=" * 78 + "\n DOLLAR CARRY · resultado con costes (mensual)\n" + "=" * 78)
    tab = pd.DataFrame({k: metricas(v) for k, v in tramos.items()}).T
    print(tab.round(2).to_string())
    print("\n  Comparacion (toda la muestra comun):")
    comunes = r.index.intersection(hml.index)
    otros = pd.DataFrame({
        "Dollar carry": metricas(r.loc[comunes]),
        "Carry clasico (3x3)": metricas(hml.loc[comunes]),
        "Siempre largo cesta": metricas(base["cesta"].loc[comunes]),
        "Siempre largo USD": metricas(-base["cesta"].loc[comunes]),
    }).T
    print("  " + otros[["anual_%", "vol_%", "sharpe", "t", "caida_max_%"]].round(2).to_string().replace("\n", "\n  "))
    corr = np.corrcoef(r.loc[comunes], hml.loc[comunes])[0, 1]
    print(f"  Correlacion con el carry clasico: {corr:+.2f}")
    mix = 0.5 * r.loc[comunes] / r.loc[comunes].std() + 0.5 * hml.loc[comunes] / hml.loc[comunes].std()
    print(f"  Mezcla 50/50 a igual riesgo: Sharpe {sharpe(mix):.2f} "
          f"(desde 2013: {sharpe(mix[mix.index >= CORTE]):.2f})")

    largo_pct = (base["pos"] > 0).mean() * 100
    print(f"\n  Tiempo largo cesta / largo USD: {largo_pct:.0f} % / {100 - largo_pct:.0f} %")
    print(f"  De donde sale: tipos {base['parte_tipos'].mean()*1200:+.2f} %/año · cambio {base['parte_fx'].mean()*1200:+.2f} %/año")
    for lado, nombre in ((1, "largo cesta"), (-1, "largo USD")):
        x = r[base["pos"] == lado]
        print(f"    cuando esta {nombre:11s}: {x.mean()*1200:+.2f} %/año en {len(x)} meses (Sharpe {sharpe(x):.2f})")

    print("\n" + "=" * 78 + "\n PRUEBAS DE APROBADO (fijadas antes de ver datos)\n" + "=" * 78)
    real, sims, p = placebo(base)
    var = variantes(tipos, usd_por)
    tA = metricas(r)["t"]
    sB = sharpe(tramos["Desde 2013"])
    frac = (var["sharpe"] > 0).mean() * 100
    A, B, C, D = tA >= 2, sB > 0, p < 0.05, frac >= 80
    print(f"  A. t toda la muestra >= 2 ........ {tA:5.2f}   {'PASA' if A else 'FALLA'}")
    print(f"  B. Sharpe desde 2013 > 0 ......... {sB:5.2f}   {'PASA' if B else 'FALLA'}")
    print(f"  C. Placebo p < 0,05 .............. {p:5.3f}   {'PASA' if C else 'FALLA'}  "
          f"(Sharpe real {real:.2f}; placebo mediana {np.median(sims):.2f}, percentil 95 {np.percentile(sims, 95):.2f})")
    print(f"  D. Variantes con Sharpe > 0 ...... {frac:4.0f} %   {'PASA' if D else 'MATIZA'}")
    veredicto = "APROBADO" if (A and B and C) else "NO PASA"
    print(f"\n  VEREDICTO: {veredicto}")
    print("\n  Variantes:")
    print("    " + var.round(2).to_string().replace("\n", "\n    "))

    print("\n" + "=" * 78 + "\n HOY\n" + "=" * 78)
    dif = tipos[DIVISAS].sub(tipos["USD"], axis=0)
    ult = tipos.dropna(how="all").index[-1]
    afd = dif.loc[ult].mean()
    print(f"  Tipos de {ult:%Y-%m}: USD {tipos.loc[ult, 'USD']*100:.2f} % · media G10 {tipos.loc[ult, DIVISAS].mean()*100:.2f} %")
    print(f"  Descuento a plazo medio: {afd*100:+.2f} pp  ->  señal: "
          f"{'LARGO CESTA / CORTO USD' if afd > 0 else 'LARGO USD / CORTO CESTA'}")
    print("  Diferencial de cada divisa frente al USD (pp): " +
          " · ".join(f"{d} {dif.loc[ult, d]*100:+.2f}" for d in DIVISAS))
    cambios = np.sign(dif.mean(axis=1)).diff().abs() > 0
    ultimo_cambio = cambios[cambios].index[-1] if cambios.any() else None
    if ultimo_cambio is not None:
        print(f"  Ultimo cambio de señal: {ultimo_cambio:%Y-%m}")
    return {"base": base, "hml": hml, "sims": sims, "p": p, "var": var, "veredicto": veredicto,
            "afd_hoy": afd, "tA": tA, "sB": sB}


# ---------------------------------------------------------------------------
# Panel (fondo negro)
# ---------------------------------------------------------------------------
def panel(R, ruta, mostrar):
    import matplotlib
    if not mostrar:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BG, INK, MUTE, GRID = "#000000", "#e8eaf0", "#8b93a3", "#1f2530"
    HL, UP, DN, PUR, BLU = "#ffaa28", "#22c55e", "#ef4444", "#a77ee6", "#4f8df7"
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GRID,
                         "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "text.color": INK,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    base, hml = R["base"], R["hml"]
    r = base["neto"]
    fig = plt.figure(figsize=(16, 9.4))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.26, left=0.05, right=0.98, top=0.88, bottom=0.07)
    col = UP if R["veredicto"] == "APROBADO" else DN
    fig.text(0.05, 0.955, "AURUM · 18 · DOLLAR CARRY", fontsize=19, weight="bold", color=INK)
    fig.text(0.05, 0.925, f"{R['veredicto']} · t {R['tA']:.2f} · Sharpe desde 2013 {R['sB']:.2f} · placebo p {R['p']:.3f} · "
             f"señal hoy: {'largo cesta / corto USD' if R['afd_hoy'] > 0 else 'largo USD / corto cesta'}",
             fontsize=10, color=col, family="DejaVu Sans Mono")

    def tit(ax, t):
        ax.set_title(t, loc="left", color=INK, fontsize=11)

    ax = fig.add_subplot(gs[0, 0])
    for s, c, lab in ((r, HL, "Dollar carry"), (hml, PUR, "Carry clásico"), (base["cesta"], MUTE, "Siempre largo cesta")):
        cur = (1 + s.fillna(0)).cumprod()
        ax.plot(cur.index, cur, color=c, lw=1.5, label=f"{lab} (x{cur.iloc[-1]:.2f})")
    ax.set_yscale("log"); ax.axvline(pd.Timestamp(CORTE), color=MUTE, ls="--", lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    tit(ax, "Crecimiento de 1 (log) · línea: 2013")

    ax = fig.add_subplot(gs[0, 1])
    a = base["afd"] * 100
    ax.plot(a.index, a, color=BLU, lw=1.1)
    ax.fill_between(a.index, 0, a, where=a > 0, color=UP, alpha=0.25, lw=0, label="largo cesta")
    ax.fill_between(a.index, 0, a, where=a < 0, color=DN, alpha=0.25, lw=0, label="largo USD")
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_ylabel("pp")
    tit(ax, "Señal: tipo medio G10 − tipo EE. UU.")

    ax = fig.add_subplot(gs[0, 2])
    rs = r.rolling(36).mean() / r.rolling(36).std() * np.sqrt(12)
    rh = hml.rolling(36).mean() / hml.rolling(36).std() * np.sqrt(12)
    ax.plot(rs.index, rs, color=HL, lw=1.4, label="Dollar carry")
    ax.plot(rh.index, rh, color=PUR, lw=1.0, label="Carry clásico")
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    tit(ax, "Sharpe de 3 años")

    ax = fig.add_subplot(gs[1, 0])
    ax.hist(R["sims"], bins=50, color=MUTE, alpha=0.8)
    ax.axvline(sharpe(r), color=HL, lw=2, label=f"real {sharpe(r):.2f}")
    ax.axvline(np.percentile(R["sims"], 95), color=DN, ls="--", lw=1, label="percentil 95 placebo")
    ax.legend(frameon=False, fontsize=8)
    tit(ax, f"Placebo: 2.000 señales desplazadas (p {R['p']:.3f})")

    ax = fig.add_subplot(gs[1, 1])
    v = R["var"].iloc[::-1]
    ax.barh(v.index, v["sharpe"], color=[UP if x > 0 else DN for x in v["sharpe"]], height=0.4, label="toda la muestra")
    ax.barh(np.arange(len(v)) - 0.4, v["sharpe_desde_2013"], height=0.35, color=BLU, alpha=0.7, label="desde 2013")
    ax.axvline(0, color=MUTE, lw=0.6)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    tit(ax, "Robustez: Sharpe por variante")

    ax = fig.add_subplot(gs[1, 2])
    anual = r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1) * 100
    ax.bar(anual.index, anual.values, color=[UP if x > 0 else DN for x in anual.values], width=0.8)
    ax.axhline(0, color=MUTE, lw=0.6)
    ax.set_ylabel("%")
    tit(ax, f"Rendimiento por año ({(anual > 0).sum()} de {len(anual)} en positivo)")
    fig.text(0.05, 0.015, "Lustig, Roussanov y Verdelhan (2014). Datos: BIS. Con costes. Contenido educativo.",
             fontsize=8, color=MUTE)
    fig.savefig(ruta, dpi=140, facecolor=BG)
    print(f"\nPanel guardado en {ruta}")
    if mostrar:
        plt.show()


# ---------------------------------------------------------------------------
# Pruebas de la mecanica
# ---------------------------------------------------------------------------
def pruebas():
    ok = True

    def check(nombre, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'OK ' if cond else 'MAL'} {nombre} {extra}")

    idx = pd.date_range("2000-01-31", periods=240, freq=FIN_MES)
    rng = np.random.default_rng(3)
    # 1) Si los diferenciales predicen el dolar, la estrategia debe ganar
    ciclo = 0.02 * np.sin(np.arange(240) / 18)
    tipos = pd.DataFrame({d: 0.03 + ciclo + rng.normal(0, 0.002, 240) for d in DIVISAS}, index=idx)
    tipos["USD"] = 0.03
    ruido = rng.normal(0, 0.01, (240, 9))
    deriva = np.r_[0, ciclo[:-1]][:, None] / 12 * 3          # la cesta sube cuando su tipo medio es mayor
    usd = pd.DataFrame(np.exp(np.cumsum(ruido + deriva, axis=0)), index=idx, columns=DIVISAS)
    b = dollar_carry(tipos, usd, coste=0)
    check("con ventaja real, Sharpe > 0,5", sharpe(b["neto"]) > 0.5, f"({sharpe(b['neto']):.2f})")
    # 2) Sin relacion, Sharpe cercano a cero en media
    shs = []
    for s in range(20):
        rg = np.random.default_rng(100 + s)
        u = pd.DataFrame(np.exp(np.cumsum(rg.normal(0, 0.01, (240, 9)) - np.r_[0, ciclo[:-1]][:, None] / 12, axis=0)),
                         index=idx, columns=DIVISAS)
        shs.append(sharpe(dollar_carry(tipos, u, coste=0)["neto"]))
    check("si el cambio anula el diferencial, Sharpe medio ≈ 0", abs(np.mean(shs)) < 0.25, f"({np.mean(shs):+.2f})")
    # 3) Sin mirar el futuro: cambiar el ultimo mes no altera nada anterior
    u2 = usd.copy(); u2.iloc[-1] *= 1.5
    t2 = tipos.copy(); t2.iloc[-1] = -0.05
    a1 = dollar_carry(tipos, usd)["neto"].iloc[:-1]
    a2 = dollar_carry(t2, u2)["neto"].iloc[:-1]
    check("cambiar el ultimo mes no altera el pasado", np.allclose(a1, a2))
    # 4) La señal del mes t+1 se conoce con datos de t-1 (retardo 1)
    b1 = dollar_carry(tipos, usd)
    esperado = np.sign(tipos[DIVISAS].sub(tipos["USD"], axis=0).mean(axis=1)).shift(2)
    check("posicion = signo del diferencial medio de hace 2 meses", (b1["pos"] == esperado.reindex(b1.index)).all())
    # 5) El coste se cobra al cambiar de lado
    c0 = dollar_carry(tipos, usd, coste=0)["neto"]
    c1 = dollar_carry(tipos, usd, coste=1)["neto"]
    giros = b1["pos"].diff().abs().fillna(b1["pos"].abs())
    check("el coste = giro x coste", np.allclose(c0 - c1, giros / 100))
    print("\nResultado:", "todo correcto." if ok else "hay algo que revisar.")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--sin-ventana", action="store_true")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if pruebas() else 1)
    print("Descargando datos (BIS)...")
    tipos, usd_por = cargar()
    R = informe(tipos, usd_por)
    R["base"].to_csv("dollar_carry_resultados.csv", index_label="fecha", date_format="%Y-%m-%d")
    panel(R, "dollar_carry.png", not a.sin_ventana)


if __name__ == "__main__":
    main()
