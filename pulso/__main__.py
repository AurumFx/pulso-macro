"""python -m pulso            estima, sella lo nuevo, actualiza el marcador y dibuja el panel
python -m pulso --ver      enseña la estimación sin guardar nada
python -m pulso --validar  repite la validación completa"""
import argparse

from . import fuentes, modelo, sellos


def main():
    ap = argparse.ArgumentParser(prog="pulso", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ver", action="store_true")
    ap.add_argument("--validar", action="store_true")
    ap.add_argument("--panel", default="panel.png")
    a = ap.parse_args()
    v, x = fuentes.comercio(), fuentes.exportaciones()
    R = modelo.fuera_de_muestra(v, x)
    val, est = modelo.validar(R), modelo.estimaciones(v, R)
    print(f"Último dato oficial: {v.index[-1]}, {v.iloc[-1]:.1f} (2021 = 100)")
    for m, e in est.items():
        print(f"Estimación {m}: {e['indice']} (rango del 80 %: {e['rango_80'][0]} a {e['rango_80'][1]}), {e['interanual_pct']:+.1f} % interanual")
    if a.validar:
        print("\nValidación fuera de muestra")
        for k, w in val.items():
            print(f"  {k:22s} {w:.5f}" if isinstance(w, float) else f"  {k:22s} {w}")
    if a.ver or a.validar:
        return
    f = sellos.sellar(v, est)
    print(f"\nSello guardado: {f}" if f else "\nNo hay meses nuevos que sellar")
    k = sellos.marcador(v)
    print(k.to_string(index=False) if len(k) else "Marcador vacío: aún no hay ningún dato con el que comparar")
    from . import estado, panel
    estado.guardar("comercio", estado.comercio(v, R, sellos.leer(), k))
    print("Panel:", panel.dibujar(v, R, sellos.leer(), val, a.panel))


if __name__ == "__main__":
    main()
