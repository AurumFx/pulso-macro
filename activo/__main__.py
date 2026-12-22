"""Panel de un activo.

    python -m activo oro.csv                 cifras y lámina (oro_panel.png)
    python -m activo eurusd.csv --nombre "EUR/USD" --decimales 4
"""
import argparse
from pathlib import Path

import numpy as np

from . import leer, resumen


def n(v, d=1):
    return f"{v:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".").replace("-", "−")


def lamina(x, k, s, nombre, dec, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as md
    import matplotlib.pyplot as plt
    ORO, TXT, GRIS, LINEA, ROJO = "#e6b64e", "#f5f0e7", "#b0a695", "#30281e", "#d98a6a"
    plt.rcParams.update({"font.family": ["DejaVu Sans"], "text.color": TXT, "font.size": 12, "axes.facecolor": "#0b0805",
                         "xtick.color": GRIS, "ytick.color": GRIS})
    fig, ax = plt.subplots(2, 2, figsize=(14, 9.4), facecolor="#0b0805", gridspec_kw={"height_ratios": [1.35, 1], "hspace": .36, "wspace": .16})
    fig.subplots_adjust(left=.06, right=.975, top=.76, bottom=.07)
    fig.text(.06, .935, nombre, fontsize=27, color=TXT)
    fig.text(.06, .9, f"Hasta el {x.index[-1]:%d/%m/%Y}. {len(x)} días de precios.", color=GRIS)
    cifras = [("Precio", n(k["precio"], dec)), ("En un año", n(k["un_año"]) + " %"), ("Frente a la media de 200", n(k["sobre_media_200"]) + " %"),
              ("Volatilidad de 20 días", n(k["vol_20"]) + " %"), ("Desde su máximo", n(k["caida_actual"]) + " %")]
    if "rango_20" in k:
        cifras.append(("Rango diario medio", n(k["rango_20"], dec)))
    for i, (a, b) in enumerate(cifras):
        fig.text(.06 + i * .915 / len(cifras), .852, a, color=GRIS, fontsize=11)
        fig.text(.06 + i * .915 / len(cifras), .815, b, fontsize=19, color=ORO if i == 0 else TXT)
    y = x.cierre.iloc[-756:]
    ax[0, 0].plot(y, color=TXT, lw=1.5, label="Precio")
    ax[0, 0].plot(s["media"].iloc[-756:], color=ORO, lw=1.5, label="Media de 200 días")
    ax[0, 0].legend(frameon=False, loc="upper left", labelcolor=TXT)
    titulos = ["Precio, últimos tres años", f"La volatilidad está por encima del {k['vol_puesto']:.0f} % de los días del último año",
               f"Caída desde máximos: la peor fue del {n(-k['caida_maxima'], 0)} %", f"Uno de cada veinte días cae un {n(-k['dia_malo'])} % o más"]
    ax[0, 1].plot(s["vol"].iloc[-756:], color=ORO, lw=1.5)
    ax[0, 1].axhline(k["vol_20"], color=GRIS, lw=.8, ls=(0, (3, 3)))
    ax[1, 0].fill_between(s["caida"].index, s["caida"], 0, color=ROJO, alpha=.55, lw=0)
    lim = float(np.quantile(np.abs(s["r"]), .995))
    _, b, p = ax[1, 1].hist(s["r"].clip(-lim, lim), bins=60, color="#6d6354")
    for i, q in zip(b, p):
        if i < k["dia_malo"]:
            q.set_facecolor(ROJO)
    ax[1, 1].set_yticks([])
    for a in (ax[0, 0], ax[0, 1]):
        a.xaxis.set_major_locator(md.YearLocator())
        a.xaxis.set_major_formatter(md.DateFormatter("%Y"))
    for a, t in zip(ax.flat, titulos):
        a.set_title(t, loc="left", fontsize=13.5, pad=10, color=TXT)
        a.grid(axis="y", color=LINEA)
        a.tick_params(length=0)
        a.margins(x=.01)
        for q in a.spines.values():
            q.set_visible(False)
    fig.text(.06, .018, "Con el historial que has dado. Lo que pasó no garantiza lo que viene. No es asesoramiento. Aurum Labs.", color=GRIS, fontsize=10)
    fig.savefig(ruta, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(prog="activo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--nombre")
    ap.add_argument("--decimales", type=int)
    a = ap.parse_args()
    x = leer(a.csv)
    k, s = resumen(x)
    dec = a.decimales if a.decimales is not None else (4 if k["precio"] < 10 else 2 if k["precio"] < 1000 else 0)
    nombre = a.nombre or Path(a.csv).stem.replace("_", " ").capitalize()
    print(f"{nombre}: {n(k['precio'], dec)}. En un año {n(k['un_año'])} %. {n(abs(k['sobre_media_200']))} % por {'encima' if k['sobre_media_200'] > 0 else 'debajo'} de su media de 200 días.")
    print(f"Volatilidad de 20 días: {n(k['vol_20'])} % anual, por encima del {k['vol_puesto']:.0f} % de los días del último año.")
    print(f"Está un {n(-k['caida_actual'])} % por debajo de su máximo; la peor caída fue del {n(-k['caida_maxima'])} %.")
    print(f"Uno de cada veinte días cae un {n(-k['dia_malo'])} % o más; el peor cayó un {n(-k['peor_dia'])} %.")
    if "rango_20" in k:
        print(f"Rango diario medio de 20 días: {n(k['rango_20'], dec)}. Es el dato que pide ¿Aguanta tu stop?")
    ruta = Path(a.csv).with_name(Path(a.csv).stem + "_panel.png")
    lamina(x, k, s, nombre, dec, ruta)
    print("Lámina:", ruta)


if __name__ == "__main__":
    main()
