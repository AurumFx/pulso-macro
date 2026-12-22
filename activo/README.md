# Panel de un activo

Resume en una lámina el historial de precios que le des: tendencia, volatilidad, caídas y cuánto se mueve al día.

```bash
python3 -m activo oro.csv
python3 -m activo eurusd.csv --nombre "EUR/USD" --decimales 4
```
Lee archivos diarios de TradingView, MetaTrader 5, Yahoo y Excel en español. Basta con una columna de fecha y otra de cierre; con máximo y mínimo calcula también el movimiento diario medio, que es lo que pide [¿Aguanta tu stop?](../stop). Hacen falta al menos 260 días.
