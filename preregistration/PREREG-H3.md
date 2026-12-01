# PREREG-H3: la ablación del líder

- **Fecha de congelado:** 2026-11-29, antes de la primera sesión real de A1 o A2.
- **Decisiones:** 0182 (foco), 0183 (métricas), 0185 (diseño), 0187 (previa en tres niveles).
- **Código:** rama `h3-ablacion-del-lider`. El commit que congela este archivo es el mismo con el que corren los brazos.
- **Hash del archivo:** `PREREG-H3.sha256`. El driver (`correr_h3.py`) no corre sesiones si este archivo cambió o no está commiteado.

## Pregunta

¿Cuánto de la ventaja de la mesa autónoma sobre el pipeline lineal reproduce un algoritmo simple que decide dónde buscar, sin un líder LLM?

## Brazos

Los dos son el pipeline lineal (orquestador, investigador, programador, laboratorio, crítico, gestor de riesgo, mejorador y aprendiz) con el mismo modelo, el mismo laboratorio y 23 envíos por sesión: 20 del investigador y 3 del mejorador.

| Brazo | Memoria | Quién decide la celda de cada idea del investigador |
|---|---|---|
| A1 | v2 (con el mapa de celdas) | el investigador, orientado por el orquestador, como en el control |
| A2 | v2 | un asignador de Thompson sampling (`team_agent/agents/asignador.py`) |

El mejorador y sus 3 ideas no cambian entre brazos.

## Asignador (A2)

- **Celdas candidatas:** hay dos grupos.
  - Las 8 familias con nombre, salvo `pares` y `otros`, por los 5 timeframes y los 35 instrumentos.
  - Las celdas de pares (`par:clase/clase`) que ya existen en el mapa, de cualquier familia salvo `otros`.

  Sobre el mapa de las sesiones 1 a 420 son 1.511 celdas.
- **Previa en tres niveles**, todos con la misma fuerza α0 = 10:
  - g = (A + 1) / (N + 2), sobre todo el mapa;
  - m = (a_f + α0·g) / (n_f + α0), la tasa de la familia en ese timeframe;
  - celda: Beta(α0·m + a_c, α0·(1 − m) + r_c).
- **Sorteo:** 20 sorteos de Thompson independientes y con reemplazo al inicio de la sesión. La semilla es `claude-cli:<número de sesión>`.
- **Celda obligatoria:** la idea que no cae en su celda se descarta y su celda se vuelve a pedir en los lotes de reposición. Se registra la tasa de cumplimiento.
- **Información:** los mismos recuentos de envíos y aprobadas por celda que ve el líder de la mesa. El asignador no se adapta dentro de la sesión.

## Siembra y datos

- Cada brazo corre sobre su propia copia de `experiment-claude` posterior a la sesión 420 (`preparar_h3.py`). El sha256 de la base copiada queda en el `manifiesto_h3.json` de cada brazo; las dos copias parten idénticas.
- El laboratorio ve datos solo hasta el corte de cada combinación ya congelada. Una combinación que se congele por primera vez se recorta en `FECHA_FINAL_LABORATORIO = 2026-09-20T23:59`.
- `config_sha` = `9cb19fea3ab546bc481ba391bb355cab37a52d65709955b27d4633e7e8704499`, el mismo de la mesa y de las sesiones 391 a 420 del control.

## Corrida

- **Brazos intercalados:** el driver elige siempre el brazo con menos sesiones limpias, y A2 si empatan.
- **Objetivo:** 30 sesiones limpias por brazo.
- **Sesión limpia:** cerrada, con ideas > 0 y ideas − procesadas − aprobadas ≤ 2 (criterio del control), con el `config_sha` de arriba, memoria v2, el asignador del brazo y número mayor que 420.
- **Sesiones no limpias:** quedan en la base y no cuentan. Sus estrategias sí entran en la memoria del brazo, como pasó en el control. Si se cortan por falta de cuota, se sigue cuando vuelve. Dos sesiones seguidas no limpias con cuota disponible frenan la corrida para revisarla.
- **Sin mirar resultados intermedios:** no se calcula ninguna tasa de A1 o A2 hasta tener las 30 sesiones limpias de los dos brazos. El driver solo cuenta sesiones limpias, no aprobadas.

## Análisis

**Principal:** la tasa de aprobación de A2 contra la de A1, en el núcleo de 19 instrumentos, con el test exacto de Fisher a dos colas y α = 0,05. Unidad: el envío. Se informa además la diferencia con su intervalo de Newcombe.

**Secundarias (descriptivas, sin corrección por multiplicidad):**

1. La misma comparación en el universo completo de 35 instrumentos.
2. A1 contra el control (sesiones 391 a 420): el efecto de la memoria v2.
3. La mesa (30 sesiones limpias) contra A2: lo que agrega el líder sobre el asignador.
4. La fracción de la brecha control → mesa que cierra cada escalón, con un intervalo bootstrap por sesión (10.000 réplicas).
5. El número efectivo de estrategias independientes de cada brazo (ratio de participación de los autovalores de la correlación de retornos fuera de muestra).
6. El costo por sesión en dólares (`session_costs.cost_usd`) y en horas.
7. El reparto por celda: la fracción de envíos de cada brazo en oro, BTC y NDX a 4h, y en celdas sin historia.
8. En A2, la tasa de cumplimiento de celdas y la tasa de aprobación de las celdas sin historia contra las que ya tenían.
9. La comparación por sesión con Mann-Whitney, como robustez.

**Potencia** (simulación con Fisher, 690 envíos por brazo): 97% para 6% contra 12%, y 76% para 6% contra 10%.

## Lectura fijada de antemano

- **A2 > A1 significativa:** decidir dónde buscar es una fuente de ventaja que un algoritmo simple captura.
- **Diferencia no significativa:** no hay evidencia de que el asignador mejore la asignación del pipeline. La fracción de brecha y su intervalo dicen si el resultado es nulo o solo sin potencia.
- En cualquier caso, la fracción de la brecha que cierra A2 es la medida de cuánto del líder reproduce el asignador.

## Diferencias declaradas con la mesa

1. Los brazos A se siembran con el control hasta la sesión 420; la mesa, hasta la 416.
2. El asignador no se adapta dentro de la sesión; el líder sí.
3. Tres combinaciones de 15 minutos (eurjpy, gbpusd y nzdusd) quedaron congeladas al 2026-10-02 antes de este experimento, igual para todos los brazos que las usen.
4. Los brazos A corren con un modelo de costos que guarda el costo en dólares por tipo de token; la mesa y el control solo guardaron la suma de tokens.

## Qué no cambia

El modelo de cada rol, el laboratorio (`config_sha`), el presupuesto de 23 envíos, los prompts de los demás roles y el criterio de sesión limpia.

## Enmienda 1 (2026-11-29, antes de la primera sesión limpia)

Se agrega sin modificar nada de lo anterior. Al momento de escribirla, A1 y A2 tienen 0 sesiones limpias, así que no se miró ningún resultado.

- **Objetivo:** 10 sesiones limpias por brazo (antes 30).
- **Corte:** la corrida se detiene el 2026-12-01 a las 06:00 (hora local) o al llegar a 10 + 10 sesiones limpias, lo que ocurra primero.
- **Mínimo para informar:** la comparación primaria se informa solo si cada brazo tiene al menos 8 sesiones limpias al corte. Con menos, se informa como descriptiva, sin contraste.
- **Potencia** (simulación con Fisher, 10 sesiones = 230 envíos por brazo): 80% para 4,7% contra 12%.
- **Motivo:** el plazo de entrega de la tesis (2026-12-01) y la cuota de uso disponible no permiten 30 + 30.

El análisis, las métricas y la lectura fijada de antemano no cambian.

## Enmienda 2 (2026-11-30, después de ver el resultado con 10 + 10)

Se agrega sin modificar nada de lo anterior. **Esta enmienda se decidió después de calcular el análisis de 10 + 10 sesiones limpias** (decisión 0195: la comparación principal no fue significativa). Por eso no altera la inferencia confirmatoria.

- **Inferencia confirmatoria:** sigue siendo la de las primeras 10 sesiones limpias por brazo, según la enmienda 1.
- **Extensión:** se corren 10 sesiones limpias más por brazo, hasta 20 + 20, con el mismo código, laboratorio, `config_sha` y criterio de sesión limpia.
- **Corte:** el 2026-12-01 a las 06:00, o al llegar a 20 + 20, lo que ocurra primero.
- **Cómo se informa:** el análisis con todas las sesiones limpias es exploratorio y se informa junto al confirmatorio, nunca en su lugar. Si cambia la conclusión, se informan las dos lecturas.
- **Motivo:** la comparación principal quedó con poca potencia, porque el asignador llevó la mayoría de los envíos de A2 fuera del núcleo.
