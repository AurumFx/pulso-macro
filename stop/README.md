# ¿Aguanta tu stop?

Estás dentro y sale un dato de EE. UU. ¿Con qué frecuencia te habría saltado el stop en la primera hora?

**[Usarlo en la web](https://aurumfx.github.io/pulso-macro/#stop)**, o en tu ordenador:

```bash
python3 -m stop EURUSD empleo 20             # 20 pips con el informe de empleo
python3 -m stop XAUUSD fed 25 --rango 60     # oro, 25 $, con un movimiento diario medio de 60 $
python3 -m stop EURUSD ipc 20 --velas eurusd_m1.csv --zona Europe/Athens   # con las velas de tu bróker (MT5, un minuto)
```
Mercados: EUR/USD, GBP/USD, USD/JPY y oro. Datos: empleo, IPC y Fed.

## Cuánto acierta
Cada fecha se estimó usando solo las anteriores.

| Dato | Fechas de prueba | Error frente a un día normal a la misma hora | Primera mitad | Segunda mitad |
|---|---|---|---|---|
| Fed | 60 | 49 % menor | 50 % | 47 % |
| Empleo | 113 | 30 % menor | 27 % | 33 % |
| IPC | 115 | 21 % menor | 14 % | 26 % |

El IPC se queda algo corto: cuando dice 29 de cada 100, ocurren 37. Las reglas se escribieron antes de ver los resultados y están en [REGLAS.md](REGLAS.md).

## Cómo funciona
Se mide lo que se movió el precio en contra en los 60 minutos siguientes a cada publicación, dividido entre lo que se movía el mercado al día en ese momento. Tu stop se divide igual, y se cuenta cuántas veces lo habría alcanzado. Es la media entre estar comprado y vendido.

## Límites
- No cuenta la horquilla ni el deslizamiento. En un dato, el bróker puede cerrarte peor de lo que pusiste.
- No dice hacia dónde irá el precio ni si conviene operar.
- Tablas hechas con velas de un minuto de HistData.com, de enero de 2015 a noviembre de 2026. Aquí solo están las frecuencias calculadas, no los precios. Tu bróker puede tener precios algo distintos.
- Fechas de la Oficina de Estadísticas Laborales de EE. UU. y de la Reserva Federal. Ninguna fuente respalda este proyecto.
