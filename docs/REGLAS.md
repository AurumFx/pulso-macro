# Reglas y resultados

Reglas escritas el 22 de diciembre de 2026, antes de ver ningún resultado. No se han cambiado.

Cada modelo se compara con una referencia que solo conoce la historia del propio dato, fuera de muestra y con ventana creciente. Se aprueba si cumple las tres:

- **A.** Error cuadrático al menos un 10 % menor y test de Clark-West con p < 0,05 (errores de Newey-West, 3 retardos).
- **B.** Mejora en las dos mitades del periodo. Si son varias series, también en al menos dos tercios.
- **C.** Sigue mejorando, con p < 0,05, sin la crisis de 2008 (sep 2008 a jun 2009) ni la covid (mar 2020 a jun 2021). En vacantes, sin 2022.

## Lo que probamos
| Modelo | Señal | Mejora | Sin crisis | Veredicto |
|---|---|---|---|---|
| **Comercio mundial** | Exportaciones de Corea, China y Japón | 45 % | 30 % | **Aprobado** |
| Exportaciones de zona euro, EE. UU., Reino Unido y otras avanzadas | La misma | 17 % | −6 % | No pasa (C) |
| Producción industrial, mundo y cinco economías | La misma | 21 % | −1 % | No pasa (C) |
| Salarios de EE. UU. | Retenciones diarias del Tesoro | 8 % | −14 % | No pasa (A y C) |
| Vacantes en EE. UU., Canadá y Reino Unido | Ofertas diarias de Indeed | 79 % | 75 % | Cumple las reglas, pero no se publica |

**Por qué no publicamos el de vacantes.** La referencia era floja, porque se estimaba con la recuperación de la covid. Frente a suponer que nada cambia, el modelo pierde en EE. UU. y solo hay 52 meses de prueba.

## Comprobaciones posteriores del modelo aprobado
Son diagnósticos hechos después; no cambian el veredicto.
- Error típico (RMSE) en toda la muestra: 2,10 puntos. Solo con Corea y Japón, sin China: 1,99. Solo con la historia del dato: 2,82.
- Con las ediciones del CPB de julio y agosto de 2026, el cambio en dos meses se revisó después 0,2 y 0,5 puntos.

## Precios de fábrica y de importación
Son los modelos 38, 39, 43, 45, 46 y 48, aprobados el 9 de diciembre de 2026 con estas reglas y repetidos el día 22 con el mismo resultado:

- Error cuadrático al menos un 10 % menor que la referencia y Clark-West con p < 0,05.
- Mejora de 2008 a 2016 y desde 2017.
- Sigue mejorando, con p < 0,05, sin el año 2022.

| Serie | Mejora | Hasta 2016 | Desde 2017 | Sin 2022 |
|---|---|---|---|---|
| Suecia, fábrica | 54 % | 49 % | 55 % | 53 % |
| Alemania, importación | 49 % | 70 % | 38 % | 58 % |
| Canadá, fábrica | 46 % | 57 % | 39 % | 46 % |
| Países Bajos, fábrica | 35 % | 41 % | 30 % | 33 % |
| Zona euro, fábrica | 33 % | 51 % | 30 % | 36 % |
| España, fábrica | 32 % | 43 % | 30 % | 31 % |
| Japón, fábrica | 28 % | 23 % | 32 % | 30 % |
| Alemania, fábrica | 27 % | 21 % | 29 % | 20 % |
| Francia, fábrica | 19 % | 33 % | 17 % | 17 % |
| Italia, fábrica | 15 % | 38 % | 14 % | 21 % |

La zona euro y sus países se examinaron juntos, como un solo modelo.

**Cuándo se sella.** Solo el mes recién terminado y solo del día 1 al 9 del mes siguiente, antes de que lo publique ningún país.
