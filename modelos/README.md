# Libro de modelos 15 a 55

41 modelos para medir la economía y los mercados. **18 pasan sus reglas y 23 no.** Están todos, porque un modelo que falla ahorra tiempo a quien iba a probar lo mismo.

Cada carpeta tiene un programa. Las reglas de aprobado están escritas al principio del código y se fijaron antes de ver los resultados.

```bash
cd 36_suecia_ipcf
python3 suecia_ipcf.py --test   # comprueba que calcula bien, sin internet
python3 suecia_ipcf.py          # baja los datos, se examina y dibuja su lámina
```
Hace falta `pip install pandas numpy matplotlib xlrd openpyxl python-calamine zstandard requests`. Los datos se bajan de su fuente oficial y no se guardan aquí.

## Pasan
| N.º | Modelo | Zona | Error al cuadrado | Resultado | Por qué |
|---|---|---|---|---|---|
| [51](51_55_medir_economia) | Comercio mundial | Mundo | 45 % menos | Pasa | Usa las exportaciones de Corea, China y Japón, que salen semanas antes. Sin 2008 ni la covid mejora un 30 %. Es el que se sella cada mes. |
| [43](41_50_tanda_precios) | Precios industriales de Suecia | Suecia | 54 % menos | Pasa | Electricidad mayorista y petróleo en coronas. Mejora un 49 % hasta 2016 y un 55 % desde 2017. |
| [19](19_nowcast_ipc) | IPC de Estados Unidos | EE. UU. | 50 % menos | Pasa | La gasolina semanal adelanta la inflación del mes. Gana en las dos mitades. |
| [45](41_50_tanda_precios) | Precios de importación de Alemania | Alemania | 49 % menos | Pasa | Petróleo en euros y cambio del euro contra el dólar. Sin 2022 mejora aún más, un 58 %. |
| [46](41_50_tanda_precios) | Precios industriales de Canadá | Canadá | 44 % menos | Pasa | Petróleo en dólares canadienses y tipo de cambio. |
| [34](34_canada_ipc) | IPC de Canadá | Canadá | 36 % menos | Pasa | La gasolina mayorista en dólares canadienses adelanta el dato del mes. |
| [48](41_50_tanda_precios) | Precios de producción de Japón | Japón | 28 % menos | Pasa | Petróleo en yenes y cambio del yen. Va mejor en los últimos años. |
| [38](38_alemania_precios_industriales) | Precios industriales de Alemania | Alemania | 27 % menos | Pasa | Electricidad mayorista y petróleo en euros. Sin 2022 mejora un 21 %. |
| [39](39_zona_euro_precios_industriales) | Precios industriales de la zona euro | Zona euro, Francia, Italia, España y Países Bajos | 25 % menos | Pasa | La misma receta que en Alemania. Mejora en los cinco casos. |
| [36](36_suecia_ipcf) | Inflación de Suecia con tipos fijos | Suecia | 18 % menos | Pasa | Electricidad mayorista. Casi no aportaba antes de 2017; la ventaja es reciente. |
| [32](32_inflacion_alimentos) | Precios de los alimentos a seis meses | 12 países | 18 % menos | Pasa | El índice mundial de la FAO, en la moneda de cada país. Mejora en los doce. |
| [25](25_nowcast_ipc_g10) | IPC en Europa | 7 economías | 5 % menos | Pasa | Petróleo en moneda local. La mejora es pequeña pero constante: gana en 6 de 7. |
| [49](41_50_tanda_precios) | Precios de importación de Japón | Japón | 83 % menos | Pasa | Casi mecánico: el índice ya contiene el precio del petróleo. Su valor es tenerlo semanas antes. |
| [47](41_50_tanda_precios) | Materias primas de Canadá | Canadá | 71 % menos | Pasa | Casi mecánico: el índice contiene el crudo. Su valor es el adelanto. |
| [41](41_50_tanda_precios) | Carburantes en el IPC | 6 economías del euro | 48 % menos | Pasa | Gasolina en euros. También es casi mecánico, pero llega antes que el dato. |
| [20](20_bonos_g10) | Pendiente y carry de bonos | G10 | Sharpe 0,37 | Pasa | La pendiente de la curva anticipa el bono a un año en 9 de 11 países. El carry entre países está plano desde 2020. |
| [26](26_27_factores_bonos) | Tendencia en bonos | G10 | Sharpe 0,39 | Pasa | Pasa por poco. Junto al carry de bonos, la mezcla da un Sharpe de 0,54 con una caída máxima del 13 %. |
| [55](51_55_medir_economia) | Vacantes de empleo | EE. UU., Canadá y Reino Unido | 79 % menos | En duda | Cumple las reglas, pero no nos fiamos: la referencia era floja, solo hay 52 meses y en EE. UU. pierde contra suponer que nada cambia. |

## No pasan
| N.º | Modelo | Zona | Error al cuadrado | Resultado | Por qué |
|---|---|---|---|---|---|
| [52](51_55_medir_economia) | Exportaciones del G10 | 4 zonas | 17 % menos | No pasa | Mejora en total, pero sin las crisis empeora un 6 %. |
| [53](51_55_medir_economia) | Producción industrial | Mundo y 5 economías | 21 % menos | No pasa | Todo el acierto viene de las crisis. Sin ellas, nada. |
| [54](51_55_medir_economia) | Salarios de Estados Unidos | EE. UU. | 8 % menos | No pasa | Impuestos retenidos cada día por el Tesoro. No llega al 10 % y sin crisis empeora. |
| [33](33_alemania_industria) | Producción industrial de Alemania | Alemania | 34 % menos | No pasa | Peaje de los camiones. No pasa por poco: con 2020 dentro el resultado no es sólido, y de 2013 a 2019 casi no aportaba. |
| [44](41_50_tanda_precios) | Precios industriales de Noruega | Noruega | 33 % menos | No pasa | Funcionaba antes de 2017. Desde entonces empeora un 6 %. |
| [40](40_traslado_bienes) | De la fábrica al IPC de bienes | 6 economías | 21 % menos | No pasa | Solo funciona en el repunte de 2021 a 2023. |
| [42](41_50_tanda_precios) | Energía del hogar en el IPC | Zona euro | 8 % menos | No pasa | Las tarifas reguladas y los contratos fijos amortiguan el precio mayorista. |
| [50](41_50_tanda_precios) | IPC general de la zona euro | Zona euro | 5 % menos | No pasa | Desde 2017 la mejora es solo del 1 %. |
| [35](35_reino_unido_ipc) | IPC del Reino Unido | Reino Unido | 4,5 % menos | No pasa | Desde 2018 manda el tope de energía del regulador, y el carburante aporta poco. |
| [37](37_noruega_ipc) | IPC de Noruega | Noruega | 3 % menos | No pasa | Una sola zona eléctrica no representa la factura del país. |
| [15](15_prima_plazo) | Prima a plazo | EE. UU. |  | No pasa | La réplica coincide con la de la Fed de Nueva York, pero no predice. |
| [16](16_growth_at_risk) | Riesgo de caída del PIB | EE. UU. | 13 % menos | No pasa | Mejora un 13 %, pero puede ser casualidad. |
| [17](17_nowcast_pib) | PIB en tiempo real | EE. UU. | 13 % menos | No pasa | Sin la pandemia, la mejora puede ser casualidad. |
| [18](18_dollar_carry) | Carry del dólar | G10 | Sharpe −0,20 | No pasa | Funcionó durante décadas. Desde 2013 pierde. |
| [21](21_prima_varianza) | Prima de volatilidad en bolsa | EE. UU. |  | No pasa | Muy bueno hasta 2012 y roto desde 2013. |
| [22](22_deriva_fomc) | La bolsa antes de la Fed | EE. UU. |  | No pasa | El efecto se ve desde 2015, pero no es sólido en toda la muestra. |
| [23](23_ciclo_subastas) | Bonos alrededor de las subastas | EE. UU. |  | No pasa | El bono a 10 años no pasa por poco. En otros plazos sí se ve. |
| [24](24_gestion_volatilidad) | Gestión por volatilidad | EE. UU. | Caída −22 % | No pasa | No gana más, pero la peor caída desde 2000 baja del 62 % al 22 %. |
| [27](26_27_factores_bonos) | Valor en bonos | G10 |  | No pasa | No se distingue del azar. |
| [28](28_recesion_curva) | Recesión según la curva de tipos | G10 |  | No pasa | No mejora la frecuencia histórica. Falla en Japón, Suiza e Italia. |
| [29](29_30_ciclo_g10) | Termómetro del ciclo | G10 |  | No pasa | Ve 24 de 46 recesiones antes que el PIB, con un 39 % de falsas alarmas. |
| [30](29_30_ciclo_g10) | Regla de Sahm | G10 |  | No pasa | No se sostiene entre países: detecta 20 de 41 recesiones, con un 59 % de falsas alarmas. |
| [31](31_nowcast_paro) | Paro de EE. UU. con peticiones semanales | EE. UU. |  | No pasa | Sin la covid es peor que mirar el paro anterior. |

## Antes de usarlos
- "Error al cuadrado" compara con un modelo que solo conoce la historia del propio dato. Los modelos de mercado se juzgan por su Sharpe.
- La validación usa datos ya revisados, no los que se veían en cada fecha.
- Los modelos 21, 22 y 24 usan `yfinance`. Yahoo solo permite uso personal: lee sus condiciones. El 22 necesita, además, tu propio archivo de futuros del S&P 500 para repetir la prueba completa.
- Para los modelos 51 a 55, ejecuta antes `python3 descargar.py`.
- El Departamento de Trabajo, la EIA, Energinet o la OCDE limitan las peticiones. Si una fuente no responde, espera un rato. La primera vez, los modelos 40 y 41 a 50 pueden tardar más de quince minutos.
- Contenido educativo. No es asesoramiento.
