# Pulso macro

**El comercio mundial, un mes antes del dato oficial.** Cada estimación se guarda antes de que salga el dato y luego se publica si acertó o falló.

[![Portada de la web: hilos de luz dorada y el panel con los modelos](docs/portada.webp)](https://aurumfx.github.io/pulso-macro/)

### [Ver la web](https://aurumfx.github.io/pulso-macro/)
Pruébalo todo sin instalar nada.

| | Qué es |
|---|---|
| [Pulso macro](#qué-hace) | El comercio mundial y los precios de fábrica de diez economías, antes del dato oficial |
| [¿Aguanta tu stop?](stop) | Con qué frecuencia el empleo, el IPC o la Fed te saltan un stop |
| [Libro de modelos](modelos) | 41 modelos con su código: 18 pasan las reglas y 23 no |
| [Panel de un activo](activo) | Resume en una lámina los precios que le des |

Hecho por [Aurum Labs](https://aurumfxlabs.com/?utm_source=github&utm_medium=readme): macro, divisas, oro e índices en español. [Cuenta gratis](https://aurumfxlabs.com/auth/entrar?volver=%2Fdashboard%2F), sin tarjeta.

*English summary below.*

![Panel del comercio mundial](panel.png)

## Qué hace
El CPB, un instituto público de Países Bajos, mide cuánta mercancía se mueve en el mundo. Es la referencia, pero tarda unos dos meses. Corea, China y Japón publican sus exportaciones mucho antes. Este modelo usa las segundas para estimar el primero.

## Cuánto acierta
Fuera de muestra, de enero de 2008 a septiembre de 2026 (225 meses):

| Medida | Resultado |
|---|---|
| Error cuadrático frente a usar solo la historia del dato | un 45 % menor |
| Lo mismo, sin 2008-09 ni la covid | un 30 % menor |
| Acierta si sube o baja en dos meses | el 74 % de las veces |
| Error típico desde 2022, en puntos | 1,15 (suponiendo que nada cambia: 1,39) |
| Test de Clark-West | t 2,66, p 0,004 |

Las reglas para darlo por bueno se escribieron antes de ver los resultados. Están en [docs/REGLAS.md](docs/REGLAS.md), junto con los cuatro modelos que probamos a la vez y no publicamos.

## Los dos primeros sellos
| Mes | Estimación (2021 = 100) | Rango del 80 % | Sellada | Dato oficial |
|---|---|---|---|---|
| Octubre de 2026 | 120,4 | 118,5 a 122,3 | 22 dic 2026 | sale el 24 dic 2026 |
| Noviembre de 2026 | 121,0 | 119,1 a 122,9 | 22 dic 2026 | pendiente |

Los sellos están en [`sellos/`](sellos) y no se modifican. Los aciertos y fallos se anotan en `marcador.csv` con la primera publicación del dato, aunque después se revise.

## Cómo usarlo
```bash
python3 -m pip install -r requirements.txt
python3 -m pulso --ver       # la estimación de hoy, sin guardar nada
python3 -m pulso --validar   # repite la validación completa
python3 -m pulso             # sella lo nuevo, actualiza el marcador y dibuja el panel
python3 -m pulso.precios --ver   # precios de fábrica y de importación
```
No hace falta ninguna clave. Con GitHub Actions se actualiza solo: el comercio, entre el 18 y el 28 de cada mes; los precios, cada lunes y del 1 al 9.

## Precios de fábrica y de importación
La misma idea con la energía y la divisa, que se conocen cada día, mientras que el índice oficial tarda semanas. Cubre Alemania, zona euro, Francia, Italia, España, Países Bajos, Suecia, Canadá y Japón, más los precios de importación de Alemania. El error baja entre un 15 % y un 54 % según la serie. Los resultados están en [docs/REGLAS.md](docs/REGLAS.md). Primer sello: enero de 2027.

## Cómo funciona
Se estima el cambio en dos meses del comercio mundial con una regresión sencilla: dos retardos del propio dato más el cambio de las exportaciones de los tres países, en dólares. Para cada mes solo se usan objetivos ya publicados en ese momento.

## Límites
- La validación usa datos **ya revisados**, no los que se veían en cada fecha. Por eso importan los sellos: esos sí son en tiempo real.
- Las exportaciones están en dólares, así que los precios y el tipo de cambio meten ruido.
- China, Corea y Japón forman parte del total que se estima. Su valor está en que salen antes.
- En 2026 el modelo ha tendido a pasarse por arriba.
- Mide la economía. No es una señal de compra o venta, ni asesoramiento.

## Datos y licencia
El código es libre (MIT). Los datos no se guardan aquí, se descargan de sus fuentes:
- [CPB World Trade Monitor](https://www.cpb.nl/en/world-trade-monitor), de uso libre citando la fuente.
- [OCDE, indicadores económicos principales](https://data-explorer.oecd.org/), CC BY 4.0.
- Precios: Eurostat, Statistics Canada, Banco de Japón, Energinet, EIA, BPI y BCE.

Ninguna de estas fuentes participa en este proyecto ni lo respalda.

Hecho por [Aurum Labs](https://aurumfxlabs.com).

---

## English
**World trade, one month before the official figure.** The CPB World Trade Monitor takes about two months to come out. This model nowcasts it from Korean, Chinese and Japanese exports, which are published weeks earlier.

- Out of sample (Jan 2008 to Sep 2026, 225 months): mean squared error 45% lower than an autoregressive benchmark, 30% lower excluding 2008-09 and Covid. Clark-West p = 0.004.
- Acceptance rules were written before seeing any result, and the models that failed are listed in [docs/REGLAS.md](docs/REGLAS.md).
- Every estimate is sealed in `sellos/` before the release and scored against the first published figure.
- The backtest uses revised data. The sealed estimates are the real-time test.

```bash
python3 -m pip install -r requirements.txt
python3 -m pulso --ver
```
Also here: factory and import price nowcasts for ten series, [stop-loss odds around US data](stop), and [41 macro models with their code](modelos), including the 23 that failed.

No API keys. MIT licence for the code. Not investment advice.
