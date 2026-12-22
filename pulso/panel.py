"""Panel en PNG: nivel con las estimaciones selladas y comparación del modelo con el dato."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as md
import matplotlib.pyplot as plt
import pandas as pd

ORO, TXT, GRIS, LINEA = "#D9B44A", "#EEEBE4", "#8E8A82", "#2B2926"
MES = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()


def dibujar(comercio, R, sellos, v, ruta="panel.png"):
    n = lambda x: f"{x:.1f}".replace(".", ",")
    nombre = lambda m: MES[m.month - 1].capitalize()
    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "text.color": TXT, "font.size": 13,
                         "xtick.color": "#A8A39A", "ytick.color": "#A8A39A", "axes.facecolor": "black"})
    ini, ult = pd.Period("2022-01", "M"), comercio.index[-1]
    dia = lambda i: [m.to_timestamp() + pd.Timedelta(days=14) for m in i]
    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 12.6), facecolor="black", gridspec_kw={"height_ratios": [1.25, 1], "hspace": .34})
    fig.subplots_adjust(top=.845, bottom=.085, left=.075, right=.955)
    fig.text(.075, .955, "El comercio mundial, un mes antes del dato oficial", fontsize=25, weight="bold", color=ORO)
    fig.text(.075, .908, "Volumen de mercancías que se mueve en el mundo, estimado con las exportaciones de Corea, China y Japón,\n"
             "que se publican semanas antes. El dato oficial (CPB, Países Bajos) tarda unos dos meses.", fontsize=13.5, color="#B9B5AD", va="center")
    w = comercio[comercio.index >= ini]
    a.plot(dia(w.index), w, color=TXT, lw=2.4)
    f = [pd.Period(m, "M") for m in sorted(sellos) if pd.Period(m, "M") > ult]
    if f:
        e = [sellos[str(m)] for m in f]
        a.plot(dia([ult] + f), [comercio.iloc[-1]] + [x["indice"] for x in e], color=ORO, lw=2.4, ls=(0, (2, 2)))
        a.vlines(dia(f), [x["rango_80"][0] for x in e], [x["rango_80"][1] for x in e], color=ORO, lw=6, alpha=.35)
        a.plot(dia(f), [x["indice"] for x in e], "o", color=ORO, ms=9)
        a.text(.985, .06, "\n".join(f"{nombre(m)}, estimado: {n(x['indice'])}" for m, x in zip(f, e)),
               transform=a.transAxes, ha="right", color=ORO, weight="bold", linespacing=1.5)
    a.annotate(f"{nombre(ult)}, dato: {n(comercio.iloc[-1])}", (dia([ult])[0], comercio.iloc[-1]), xytext=(-14, 14), textcoords="offset points", ha="right")
    a.set_title("Nivel (2021 = 100)", loc="left", fontsize=16, weight="bold", pad=12)
    z = R[R.index >= ini]
    b.bar(dia(z.index), z.y, width=20, color="#57534B", label="Lo que pasó")
    b.plot(dia(z.index), z.f1, "o-", color=ORO, ms=5, lw=1.8, label="Lo que estimaba el modelo")
    b.axhline(0, color="#6b675f", lw=1)
    b.set_title("Cambio en dos meses (%)", loc="left", fontsize=16, weight="bold", pad=12)
    b.legend(frameon=False, loc="lower right", ncol=2, labelcolor=TXT, bbox_to_anchor=(1, 1.0))
    for x in (a, b):
        x.grid(axis="y", color=LINEA)
        for k in ("top", "right", "left"):
            x.spines[k].set_visible(False)
        x.spines["bottom"].set_color(LINEA)
        x.tick_params(length=0)
        x.set_xlim(pd.Timestamp("2021-12-20"), (R.index[-1] + 2).to_timestamp() + pd.Timedelta(days=19))
        x.xaxis.set_major_locator(md.YearLocator())
        x.xaxis.set_major_formatter(md.DateFormatter("%Y"))
    fig.text(.075, .022, f"Fuera de muestra desde 2008: error cuadrático un {v['mejora']:.0f} % menor que con la historia del propio dato "
             f"(un {v['sin_crisis']:.0f} % sin 2008 ni covid).\nBarras doradas: rango del 80 %. Calculado con datos ya revisados. "
             "Fuentes: CPB, OCDE. Aurum Labs. No es asesoramiento.", fontsize=11, color=GRIS, linespacing=1.5)
    fig.savefig(ruta, dpi=130, facecolor="black")
    plt.close(fig)
    return ruta
