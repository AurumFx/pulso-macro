"""¿Aguanta tu stop?

    python -m stop EURUSD empleo 20              stop de 20 pips; en el oro, en dólares
    python -m stop XAUUSD fed 25 --rango 60      con el rango diario medio de hoy (recomendado)
    python -m stop EURUSD ipc 20 --velas eurusd_m1.csv --zona Europe/Athens    con tus velas de MT5
"""
import argparse
import datetime as dt

from . import PIP, cargar, probabilidad, stop_para, tablas

NOMBRE = {"empleo": "el empleo de EE. UU.", "ipc": "el IPC de EE. UU.", "fed": "la decisión de la Fed"}


def main():
    ap = argparse.ArgumentParser(prog="stop", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mercado", choices=sorted(PIP))
    ap.add_argument("dato", choices=sorted(NOMBRE))
    ap.add_argument("stop", type=float, help="en pips; en el oro, en dólares")
    ap.add_argument("--rango", type=float, help="media de máximo menos mínimo de los últimos 20 días, en la misma unidad")
    ap.add_argument("--velas", help="velas de un minuto exportadas de MT5")
    ap.add_argument("--zona", default="Europe/Athens", help="zona horaria de tu bróker")
    a = ap.parse_args()
    t, u = cargar(), "$" if a.mercado == "XAUUSD" else "pips"
    rango, cuando = t["mercados"][a.mercado]["rango"], t["mercados"][a.mercado]["rango_a"]
    if a.velas:
        fechas = {k: {dt.date.fromisoformat(x) for x in v} for k, v in t["fechas"].items()}
        z, r = tablas.recorridos(tablas.leer_mt5(a.velas, a.zona), fechas)
        propio = tablas.curvas(z, fechas)
        if propio[a.dato]["publicaciones"] < 24:
            raise SystemExit(f"Solo hay {propio[a.dato]['publicaciones']} publicaciones en tus velas. Hacen falta 24 o más.")
        t = {**t, "mercados": {a.mercado: propio}}
        rango, cuando = r.iloc[-1] / PIP[a.mercado], r.index[-1]
    if a.rango:
        rango, cuando = a.rango, "el que has puesto"
    p, n = probabilidad(t, a.mercado, a.dato, a.stop, rango)
    print(f"{a.mercado}, {NOMBRE[a.dato]}, stop de {a.stop:g} {u}. Rango diario medio: {rango:.0f} {u} ({cuando})")
    print(f"  Con el dato, salta en la primera hora {100 * p:.0f} de cada 100 veces ({t['mercados'][a.mercado][a.dato]['publicaciones']} publicaciones)")
    print(f"  Un día normal a esa hora, {100 * n:.0f} de cada 100")
    print(f"  Para que salte 1 de cada 4 veces: {stop_para(t, a.mercado, a.dato, .25, rango):.0f} {u}")
    print("  Sin contar horquilla ni deslizamiento. No es asesoramiento.")


if __name__ == "__main__":
    main()
