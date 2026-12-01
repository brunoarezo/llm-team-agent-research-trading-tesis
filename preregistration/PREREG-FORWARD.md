# PREREG-FORWARD: test hacia adelante de H4

- **Fecha de congelado:** 2026-11-29, antes de calcular cualquier métrica sobre la ventana. Las series del seguimiento semanal hasta el 2026-10-23 ya se habían publicado en el catálogo; se declara más abajo.
- **Decisiones:** 0182, 0183 y 0189 (este test).
- **Predicciones:** salen de `analisis_tesis/deflacion_fabrica.py` (B1) y están en `analisis_tesis/salida_h4/prediccion_b1.json` y `prediccion_hacia_adelante.json`, generadas antes de este congelado.

## Ventana

- **Barras:** desde la primera barra posterior al final de la serie fuera de muestra con la que se juzgó cada estrategia (el corte del laboratorio, 2026-09-18 en casi todas) hasta la última barra anterior al 2026-11-28 00:00. Son unas 10 semanas.
- **Datos:** bajados de MT5 el 2026-11-29 con `seguimiento.actualizar`.
- **Excepciones:**
  - aapl, jpm y bnbusd no tienen barras nuevas después del 2026-10-23;
  - xrpusd, ltcusd, adausd y solusd llegan al 2026-11-19.

  Se usa lo que haya de cada una. Una estrategia con menos de 10 días hábiles en la ventana queda fuera.

## Qué se re-ejecuta

- **Estrategias:** el mismo código y los mismos parámetros con los que se juzgó cada una, sin reoptimizar, con el motor del laboratorio y los costos del laboratorio (media horquilla más comisión).
- **Verificación:** el prefijo de cada serie re-ejecutada tiene que coincidir con la serie original (veredicto `identica` o `solo_ultima_barra` de `seguimiento.reejecucion`); la que no coincide se excluye y se informa.
- **Universo:**
  - todas las aprobadas del control (352) y de la mesa (139);
  - todas las rechazadas de la mesa con serie fuera de muestra (399);
  - 400 rechazadas del control con serie fuera de muestra, elegidas al azar con la semilla 20261129.
- **Estadístico de cada estrategia:** el t de sus retornos diarios en la ventana (media / desvío × √n) y su Sharpe anualizado.

## Contrastes (todos fijados acá)

1. **La predicción de B1.**
   - B1 predice que tienen retorno positivo en la ventana:
     - el 58,2% de las aprobadas del control (204,9 de 352);
     - el 58,7% de las aprobadas de la mesa (81,6 de 139);
     - el 52,6% de las rechazadas del control y el 54,4% de las de la mesa.
   - Se informa lo observado con su intervalo binomial y si la predicción cae adentro.
   - Además, la correlación de Spearman entre `p_real` (B1) y el t hacia adelante, con una cola, esperando que sea mayor que 0.
2. **Aprobadas contra rechazadas,** en el control y en la mesa por separado: Mann-Whitney del t hacia adelante, con una cola, esperando que las aprobadas sean mayores.
3. **Mesa contra control:** Mann-Whitney, a dos colas, del t hacia adelante de las aprobadas de cada brazo.
4. **Memorización:** las aprobadas en las celdas de oro, bitcoin y Nasdaq 100 (xauusd, btcusd y ndx, cualquier familia y marco) contra el resto de las aprobadas. Mann-Whitney a dos colas. Si el modelo "recordaba" esos activos, su ventaja tendría que caer más fuera del período conocido.
5. **Cartera contra benchmark:**
   - **Cartera:** pesos iguales entre las aprobadas de cada brazo, con retornos diarios.
   - **Benchmark:** comprar y mantener a pesos iguales los mismos instrumentos, escalado para tener la misma volatilidad que la cartera en el tramo fuera de muestra original. Se usa la volatilidad y no la "exposición media" porque las series de retornos no guardan la posición; se declara como desvío respecto del texto del V3.
   - **Se informa:** el Sharpe de cada uno en la ventana y la diferencia, con un intervalo bootstrap por bloques de 5 días (5.000 réplicas).

**Nivel:** α = 0,05 en cada contraste, sin corrección: son cinco preguntas distintas. Se informan todos, salgan como salgan.

## Potencia (declarada antes de mirar)

Con 50 días hábiles, una estrategia con un Sharpe verdadero de 1 tiene un t esperado de apenas 0,45 en la ventana. Los contrastes individuales tienen poca potencia; el agregado de las 491 aprobadas tiene más. Un resultado nulo no refuta la deflación: se lee junto con su intervalo.

## Lo que ya se había visto

- **Ya visto:** el seguimiento semanal re-ejecutó las aprobadas del control hasta el 2026-10-23 y las publicó en el catálogo web. Bruno pudo ver esas curvas, pero ninguna estrategia se eligió, modificó ni descartó por ellas: las aprobadas estaban congeladas desde su sesión.
- **No visto:** las aprobadas de la mesa, las rechazadas y todo lo posterior al 2026-10-23.

## Lo que no se modela

El swap y el deslizamiento: el motor no los cobra. Es la misma limitación de todo el laboratorio, y se declara. La validación con costos reales del bróker es la de MetaTrader 5, que solo existe para el control.
