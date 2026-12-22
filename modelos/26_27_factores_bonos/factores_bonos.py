"""
AURUM · Modelos 26 y 27 · Tendencia y valor en los bonos del G10
================================================================
 - 26 · Tendencia: Moskowitz, Ooi y Pedersen (2012), "Time series momentum",
   Journal of Financial Economics 104(2). Si el bono de un pais ha rendido por
   encima de la liquidez en los ultimos 12 meses, se compra; si no, se vende.
 - 27 · Valor: Asness, Moskowitz y Pedersen (2013), "Value and momentum
   everywhere", Journal of Finance 68(3). En bonos, el valor es lo que ha subido
   el tipo a 10 años frente a hace 5 años: se compran los bonos que mas se han
   abaratado y se venden los que mas se han encarecido.

Datos y aproximaciones (las mismas que el modelo 20)
----------------------------------------------------
OCDE: bono a 10 años y tipo a 3 meses de 12 paises, medias mensuales.
Exceso mensual del bono sobre el tipo corto local con duracion y convexidad.
Como son medias del mes, todas las señales llevan 1 MES DE RETRASO.

REGLAS DE APROBADO (fijadas ANTES de ver ningun resultado)
---------------------------------------------------------
 26 · Tendencia: por pais, signo del exceso de los 12 meses anteriores; cada
      posicion ajustada a un 10 % de volatilidad anual con su volatilidad de 36
      meses (tope 3 veces); cartera = media de los paises; coste 0,02 % por giro.
 27 · Valor: tipo a 10 años menos su media de hace 4,5-5,5 años; largo en los 3
      paises con mas valor y corto en los 3 con menos, a partes iguales.
 Para cada uno, desde 1990:
 A. t >= 2.   B. Sharpe > 0 desde 2013.   C. Placebo (posiciones desplazadas
 en el tiempo, 2.000 veces) p < 0,05.   Pasa si cumple A, B y C.
 26 · D (matiza): alfa positivo frente a estar siempre largo en bonos con la
      misma volatilidad.

Uso:
    python3 factores_bonos.py              # informe + panel (factores_bonos.png)
    python3 factores_bonos.py --test
    python3 factores_bonos.py --sin-ventana
Requisitos: pandas, numpy, matplotlib.  Contenido educativo, no es asesoramiento.
"""

import argparse
import io
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

CACHE = "datos_cache"
PAISES = ["USA", "DEU", "GBR", "JPN", "CAN", "AUS", "NZL", "CHE", "SWE", "NOR", "FRA", "ITA"]
NOMBRES = {"USA": "EE. UU.", "DEU": "Alemania", "GBR": "Reino Unido", "JPN": "Japón", "CAN": "Canadá",
           "AUS": "Australia", "NZL": "N. Zelanda", "CHE": "Suiza", "SWE": "Suecia", "NOR": "Noruega",
           "FRA": "Francia", "ITA": "Italia"}
URL = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_KEI@DF_KEI,4.0/"
       + "+".join(PAISES) + ".M......?startPeriod=1970-01&format=csvfile")
INICIO = pd.Period("1990-01", "M")
CORTE = pd.Period("2013-01", "M")
VOL_OBJ = 0.10
TOPE = 3.0
COSTE = 0.02


# ---------------------------------------------------------------------------
# Datos (iguales que el modelo 20)
# ---------------------------------------------------------------------------
def _ssl():
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def cargar():
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, "ocde_tipos_g10.csv")
    if not (os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400):
        for intento in range(3):
            try:
                req = urllib.request.Request(URL, headers={"User-Agent": "pulso-macro/1.0 (+https://github.com/AurumFx/pulso-macro)"})
                with urllib.request.urlopen(req, timeout=200, context=_ssl()) as r:
                    texto = r.read().decode("utf-8")
                break
            except Exception:
                if intento == 2:
                    raise
                time.sleep(30)
        d = pd.read_csv(io.StringIO(texto))
        d = d[d["MEASURE"].isin(["IRLT", "IR3TIB", "IRSTCI"]) & (d["FREQ"] == "M")]
        d.to_csv(f, index=False)
    d = pd.read_csv(f)
    d["p"] = pd.PeriodIndex(d["TIME_PERIOD"], freq="M")
    piv = d.pivot_table(index="p", columns=["MEASURE", "REF_AREA"], values="OBS_VALUE")
    largo = piv["IRLT"].reindex(columns=PAISES) / 100
    corto = piv["IR3TIB"].reindex(columns=PAISES).combine_first(piv["IRSTCI"].reindex(columns=PAISES)) / 100
    return largo, corto


def duracion_convexidad(y, n=10):
    t = np.arange(1, n + 1)[None, :]
    y = np.asarray(y, float)[:, None]
    c = np.where(t == n, 1 + y, y)
    df = (1 + y) ** (-t)
    p = (c * df).sum(1)
    return (t * c * df).sum(1) / p / (1 + y[:, 0]), (t * (t + 1) * c * df).sum(1) / p / (1 + y[:, 0]) ** 2


def excesos_mensuales(largo, corto):
    out = {}
    for p in largo.columns:
        y = largo[p]
        ok = y.notna()
        D = pd.Series(np.nan, index=y.index)
        C = pd.Series(np.nan, index=y.index)
        if ok.any():
            d, c = duracion_convexidad(y[ok].values)
            D[ok], C[ok] = d, c
        dy = y.diff()
        out[p] = y.shift(1) / 12 - D.shift(1) * dy + 0.5 * C.shift(1) * dy ** 2 - corto[p].shift(1) / 12
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Señales (fila t = posicion que se aplica al exceso del mes t)
# ---------------------------------------------------------------------------
def pesos_tendencia(m):
    """Signo de los 12 meses que acaban en t-2 (un mes de retraso) y ajuste a 10 % de volatilidad."""
    señal = np.sign(m.rolling(12).sum()).shift(2)
    vol = (m.rolling(36, min_periods=24).std() * np.sqrt(12)).shift(2)
    return (señal * (VOL_OBJ / vol)).clip(-TOPE, TOPE)


def pesos_largo(m):
    vol = (m.rolling(36, min_periods=24).std() * np.sqrt(12)).shift(2)
    return (VOL_OBJ / vol).clip(upper=TOPE)


def rango_3x3(señal, n=3):
    W = pd.DataFrame(0.0, index=señal.index, columns=señal.columns)
    for t, fila in señal.iterrows():
        fila = fila.dropna()
        if len(fila) >= 2 * n:
            o = fila.sort_values()
            W.loc[t, o.index[-n:]] = 1 / n
            W.loc[t, o.index[:n]] = -1 / n
    return W


def pesos_valor(largo, n=3):
    """Tipo a 10 años menos su media de hace 54-66 meses; conocido en t-2."""
    hace5 = largo.shift(54).rolling(13).mean()
    val = (largo - hace5).shift(2)
    return rango_3x3(val, n), val


def pesos_carry(largo, corto, n=3):
    return rango_3x3((largo - corto).shift(2), n)


def cartera(W, m, media=False, coste=COSTE):
    """media=True: media de los paises con posicion (tendencia); False: suma de pesos (largo-corto)."""
    P = W.where(m.notna())
    bruto = (P * m).sum(axis=1, min_count=1)
    if media:
        n = P.notna().sum(axis=1).replace(0, np.nan)
        bruto = bruto / n
        giro = P.fillna(0).diff().abs().sum(axis=1) / n
    else:
        giro = P.fillna(0).diff().abs().sum(axis=1)
    r = (bruto - giro * coste / 100).dropna()
    return r[r.index >= INICIO]


def sharpe(r):
    r = r.dropna()
    return r.mean() / r.std() * np.sqrt(12) if len(r) > 12 and r.std() > 0 else np.nan


def placebo(W, m, media, veces=2000, semilla=11):
    rng = np.random.default_rng(semilla)
    Wv = W.values
    sims = []
    for _ in range(veces):
        k = rng.integers(24, len(Wv) - 24)
        Ws = pd.DataFrame(np.roll(Wv, k, axis=0), index=W.index, columns=W.columns)
        sims.append(sharpe(cartera(Ws, m, media)))
    return np.array(sims)


def alfa(y, x):
    d = pd.concat([y, x], axis=1).dropna()
    X = np.column_stack([np.ones(len(d)), d.iloc[:, 1]])
    b, *_ = np.linalg.lstsq(X, d.iloc[:, 0], rcond=None)
    e = d.iloc[:, 0] - X @ b
    cov = np.linalg.inv(X.T @ X) * (e @ e / (len(e) - 2))
    return b[0] * 1200, b[0] / np.sqrt(cov[0, 0])


def veredicto(r, sims, nombre):
    sr = sharpe(r)
    t = r.mean() / r.std() * np.sqrt(len(r))
    s13 = sharpe(r[r.index >= CORTE])
    p = (np.sum(sims >= sr) + 1) / (len(sims) + 1)
    A, B, C = t >= 2, s13 > 0, p < 0.05
    cur = (1 + r).cumprod()
    print(f"\n  {nombre}: {r.mean()*1200:+.2f} %/año · vol {r.std()*np.sqrt(12)*100:.1f} % · Sharpe {sr:.2f} · "
          f"caída máx {(cur / cur.cummax() - 1).min()*100:.1f} %")
    print(f"    A. t >= 2 .................. {t:5.2f}   {'PASA' if A else 'FALLA'}")
    print(f"    B. Sharpe desde 2013 > 0 ... {s13:5.2f}   {'PASA' if B else 'FALLA'}")
    print(f"    C. Placebo p < 0,05 ........ {p:5.3f}   {'PASA' if C else 'FALLA'}  (percentil 95 {np.percentile(sims, 95):.2f})")
    v = "APROBADO" if (A and B and C) else "NO PASA"
    print(f"    VEREDICTO: {v}")
    return v, sr, p, s13


def informe():
    print("Descargando datos (OCDE)...")
    largo, corto = cargar()
    m = excesos_mensuales(largo, corto)
    print(f"  12 paises hasta {largo.dropna(how='all').index[-1]}")
    Wt, Wl = pesos_tendencia(m), pesos_largo(m)
    Wv, _ = pesos_valor(largo)
    Wc = pesos_carry(largo, corto)
    rt, rl = cartera(Wt, m, media=True), cartera(Wl, m, media=True)
    rv, rc = cartera(Wv, m), cartera(Wc, m)
    print("\n" + "=" * 78 + "\n PRUEBAS DE APROBADO (fijadas antes de ver datos)\n" + "=" * 78)
    print("  Calculando placebos (2.000 por modelo)...")
    st, sv = placebo(Wt, m, True), placebo(Wv, m, False)
    v26 = veredicto(rt, st, "26 · Tendencia en bonos")
    a, ta = alfa(rt, rl)
    print(f"    D. Alfa frente a siempre largo (misma vol): {a:+.2f} %/año, t {ta:.2f}   {'PASA' if a > 0 else 'MATIZA'}")
    print(f"       Siempre largo: Sharpe {sharpe(rl):.2f}; desde 2013 {sharpe(rl[rl.index >= CORTE]):.2f}")
    v27 = veredicto(rv, sv, "27 · Valor en bonos")

    print("\n" + "=" * 78 + "\n JUNTOS: carry (20), tendencia (26) y valor (27)\n" + "=" * 78)
    F = pd.concat([rc.rename("carry"), rt.rename("tendencia"), rv.rename("valor")], axis=1).dropna()
    print("  Correlaciones:\n    " + F.corr().round(2).to_string().replace("\n", "\n    "))
    mezcla = (F / F.std()).mean(axis=1) * F.std().mean()
    print(f"  Mezcla a igual riesgo: Sharpe {sharpe(mezcla):.2f} (desde 2013 {sharpe(mezcla[mezcla.index >= CORTE]):.2f})")

    print("\n" + "=" * 78 + "\n HOY · posiciones para el proximo mes\n" + "=" * 78)
    ult = largo.dropna(how="all").index[-1]
    mom = m.rolling(12).sum().loc[ult]
    vol = (m.rolling(36, min_periods=24).std() * np.sqrt(12)).loc[ult]
    hace5 = largo.shift(54).rolling(13).mean().loc[ult]
    hoy = pd.DataFrame({"exceso_12m_%": mom * 100, "tendencia": np.sign(mom).map({1: "LARGO", -1: "CORTO"}),
                        "peso_tendencia": (np.sign(mom) * VOL_OBJ / vol).clip(-TOPE, TOPE),
                        "10a_hoy_%": largo.loc[ult] * 100, "10a_hace_5_años_%": hace5 * 100,
                        "valor_pp": (largo.loc[ult] - hace5) * 100})
    hoy.index = [NOMBRES[p] for p in hoy.index]
    hoy = hoy.dropna(subset=["valor_pp"]).sort_values("valor_pp", ascending=False)
    hoy["valor"] = ""
    hoy.iloc[:3, -1] = "LARGO"
    hoy.iloc[-3:, -1] = "CORTO"
    print(f"  Con datos hasta {ult}:")
    print("    " + hoy.round(2).to_string().replace("\n", "\n    "))
    return {"rt": rt, "rl": rl, "rv": rv, "rc": rc, "st": st, "sv": sv, "v26": v26, "v27": v27, "F": F,
            "mezcla": mezcla, "hoy": hoy, "ult": ult}


def panel(S, ruta, mostrar):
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
    ts = lambda idx: idx.to_timestamp()
    fig = plt.figure(figsize=(16, 9.4))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.28, left=0.06, right=0.98, top=0.88, bottom=0.07)
    ok = "APROBADO" in (S["v26"][0], S["v27"][0])
    fig.text(0.05, 0.955, "AURUM · 26 y 27 · TENDENCIA Y VALOR EN BONOS G10", fontsize=19, weight="bold", color=INK)
    fig.text(0.05, 0.925, f"Tendencia: {S['v26'][0]} (Sharpe {S['v26'][1]:.2f}, placebo p {S['v26'][2]:.3f}) · "
             f"Valor: {S['v27'][0]} (Sharpe {S['v27'][1]:.2f}, placebo p {S['v27'][2]:.3f})",
             fontsize=10, color=UP if ok else DN, family="DejaVu Sans Mono")

    def tit(ax, t):
        ax.set_title(t, loc="left", color=INK, fontsize=11)

    ax = fig.add_subplot(gs[0, 0:2])
    for r, c, lab in ((S["rt"], HL, "26 tendencia"), (S["rl"], MUTE, "siempre largo"), (S["rv"], PUR, "27 valor"),
                      (S["rc"], BLU, "20 carry"), (S["mezcla"], UP, "mezcla 20+26+27")):
        cur = (1 + r).cumprod()
        ax.plot(ts(cur.index), cur, color=c, lw=1.4 if c in (HL, UP) else 1.0, label=f"{lab} (x{cur.iloc[-1]:.2f})")
    ax.set_yscale("log")
    ax.axvline(CORTE.to_timestamp(), color=MUTE, ls="--", lw=0.8)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    tit(ax, "Crecimiento de 1 (log, exceso sobre liquidez) · línea: 2013")

    ax = fig.add_subplot(gs[0, 2])
    c = S["F"].corr()
    ax.imshow(c.values, cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(c.columns); ax.set_yticks(range(3)); ax.set_yticklabels(c.index)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center", color="black", fontsize=10)
    ax.grid(False)
    tit(ax, "Correlación entre las tres señales")

    for k, (sims, r, nombre) in enumerate(((S["st"], S["rt"], "tendencia"), (S["sv"], S["rv"], "valor"))):
        ax = fig.add_subplot(gs[1, k])
        ax.hist(sims, bins=50, color=MUTE, alpha=0.8)
        sr = sharpe(r)
        ax.axvline(sr, color=HL, lw=2, label=f"real {sr:.2f}")
        ax.axvline(np.percentile(sims, 95), color=DN, ls="--", lw=1, label="percentil 95")
        ax.legend(frameon=False, fontsize=8)
        tit(ax, f"Placebo de {nombre}")

    ax = fig.add_subplot(gs[1, 2])
    h = S["hoy"].iloc[::-1]
    y = np.arange(len(h))
    ax.barh(y + 0.2, h["peso_tendencia"], 0.38, color=[UP if v > 0 else DN for v in h["peso_tendencia"]], label="tendencia (peso)")
    ax.barh(y - 0.2, h["valor_pp"], 0.38, color=PUR, alpha=0.8, label="valor (pp frente a hace 5 años)")
    ax.set_yticks(y); ax.set_yticklabels(h.index, fontsize=8)
    ax.axvline(0, color=MUTE, lw=0.6)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    tit(ax, f"Hoy ({S['ult']})")
    fig.text(0.05, 0.015, "Moskowitz, Ooi y Pedersen (2012); Asness, Moskowitz y Pedersen (2013). Datos: OCDE (medias mensuales). Contenido educativo.",
             fontsize=8, color=MUTE)
    fig.savefig(ruta, dpi=140, facecolor=BG)
    print(f"\nPanel guardado en {ruta}")
    if mostrar:
        plt.show()


def pruebas():
    ok = True

    def check(nombre, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'OK ' if cond else 'MAL'} {nombre} {extra}")

    idx = pd.period_range("1980-01", periods=480, freq="M")
    rng = np.random.default_rng(21)
    mu = np.zeros(480)
    for t in range(1, 480):
        mu[t] = 0.97 * mu[t - 1] + rng.normal(0, 0.0015)
    m = pd.DataFrame({p: mu + rng.normal(0, 0.015, 480) for p in ["A", "B", "C", "D"]}, index=idx)
    W = pesos_tendencia(m)
    r = cartera(W, m, media=True, coste=0)
    check("con tendencia real, la estrategia gana (Sharpe > 0,3)", sharpe(r) > 0.3, f"({sharpe(r):.2f})")
    m2 = m.copy()
    m2.iloc[300:] = 0.5
    W2 = pesos_tendencia(m2)
    check("la posicion de un mes no usa el exceso de ese mes ni el anterior",
          np.allclose(W.iloc[:301].fillna(0), W2.iloc[:301].fillna(0)))
    y = pd.DataFrame({p: np.r_[np.full(360, 0.05), np.full(120, 0.05 + (0.02 if p == "A" else -0.02 if p == "B" else 0))]
                      for p in ["A", "B", "C", "D", "E", "F"]}, index=idx)
    Wv, _ = pesos_valor(y, n=1)
    t = idx[400]
    check("valor: compra el que mas ha subido de tipo y vende el que mas ha bajado",
          Wv.loc[t, "A"] == 1 and Wv.loc[t, "B"] == -1, f"(A {Wv.loc[t, 'A']}, B {Wv.loc[t, 'B']})")
    check("la volatilidad objetivo nunca pasa del tope", pesos_tendencia(m).abs().max().max() <= TOPE + 1e-12)
    print("\nResultado:", "todo correcto." if ok else "hay algo que revisar.")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--sin-ventana", action="store_true")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if pruebas() else 1)
    S = informe()
    S["hoy"].to_csv("factores_bonos_hoy.csv")
    pd.concat([S["rc"].rename("carry"), S["rt"].rename("tendencia"), S["rv"].rename("valor")], axis=1).to_csv(
        "factores_bonos_rentabilidades.csv", index_label="mes")
    panel(S, "factores_bonos.png", not a.sin_ventana)


if __name__ == "__main__":
    main()
