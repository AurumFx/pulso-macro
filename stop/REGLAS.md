# ¿Aguanta tu stop? · reglas

Escritas el 22 de diciembre de 2026, antes de calcular ningún resultado con estos datos. Antes hubo una prueba rápida con velas de una hora de 2024 a 2026; esta usa velas de un minuto desde 2015.

## Qué se mide
- Mercados: EUR/USD, GBP/USD, USD/JPY y oro (XAU/USD).
- Datos: empleo de EE. UU. e IPC de EE. UU. (8:30 de Nueva York) y decisión de la Fed (14:00). Se quitan las decisiones de la Fed fuera de hora.
- Ya estás dentro cuando sale el dato. Precio de referencia: cierre del minuto anterior.
- El stop salta si el precio va en contra esa distancia en los 60 minutos siguientes. Se hace la media entre estar comprado y vendido.
- La distancia se mide en rangos diarios: stop dividido entre la media del rango (máximo menos mínimo) de los 20 días anteriores.

## Qué compara
- **Con dato:** frecuencia con la que ese stop saltó en las publicaciones anteriores del mismo dato y mercado (mínimo 24).
- **Referencia:** la misma hora en días anteriores sin ninguno de los tres datos.
- Siempre fuera de muestra: solo se usan fechas anteriores. Stops de 0,15, 0,25, 0,35 y 0,5 rangos.

## Cuándo pasa (cada dato por separado)
- **A.** Error de Brier al menos un 10 % menor que la referencia, con p < 0,05 (t por fecha, una cola).
- **B.** Mejora en las dos mitades del periodo.
- **C.** Mejora en al menos tres de los cuatro mercados.
- **D.** Calibración: por tramos de probabilidad de 20 puntos con 60 casos o más, lo que dice y lo que ocurre se separan menos de 10 puntos.

El dato que no pase no se publica en la herramienta.

## Corrección de datos (mismo día)
La primera pasada medía una hora antes en verano: la fuente dice que sus velas no cambian de hora, pero sí siguen la hora de Nueva York. Se comprobó mirando en qué minuto salta el precio el día del dato. También se quitó el 22 de agosto de 2025, que no es una decisión de tipos. Las reglas no cambiaron. Desde 2019 el cambio de hora sigue el calendario europeo, y también se ajustó.
