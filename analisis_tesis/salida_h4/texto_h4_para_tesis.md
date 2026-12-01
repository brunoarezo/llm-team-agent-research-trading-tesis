# H4: texto para reemplazar los [PENDIENTE] del V3

> **Superado (2026-11-29):** el benchmark de este borrador perdía los lunes y la lectura "H4 se rechaza" se corrigió a "no se confirma" (decisión 0193). El texto vigente está en el V4 de Drive.

Fuentes:
- `analisis_tesis/deflacion_fabrica.py` (B1);
- `analisis_tesis/hacia_adelante.py` (B2);
- `preregistration/PREREG-FORWARD.md` (commit 11efc56);
- decisión 0192.

## Experimento 4 (descripción)

La ventana hacia adelante va desde el final de la serie fuera de muestra con la que se juzgó cada estrategia hasta el 27 de noviembre de 2026. Los datos se bajaron de MetaTrader 5 el 29 de noviembre.

Se re-ejecutaron, con su código y sus parámetros congelados:
- las 352 aprobadas del control y las 139 de la mesa;
- 400 rechazadas del control, elegidas al azar;
- las 399 rechazadas de la mesa que tenían serie fuera de muestra.

Las 1.290 re-ejecuciones reprodujeron la serie original barra a barra: 1.075 idénticas y 215 que solo difieren en la última barra original.

## Resultados: deflación a escala de fábrica (B1)

**N efectivo.** Llegaron a tener serie fuera de muestra 5.743 estrategias. Agrupadas por la correlación de sus retornos diarios, la silueta máxima se alcanza con 1.430 grupos. El ratio de participación de los autovalores da 121.

**Vara de Harvey, Liu y Zhu.** Con 1.430 pruebas efectivas, el t crítico de Bonferroni es 3,98. Las aprobadas que la superan son muy pocas:

| | Aprobadas | t > 2 | Bonferroni / Holm | BHY |
|---|---|---|---|---|
| Control (todas) | 352 | 139 | 4 | 5 |
| Control, sesiones 391-420 | 29 | 14 | 1 | 1 |
| Mesa, sesiones de H1 | 129 | 67 | 1 | 1 |

**Bayes empírico.** El modelo de mezcla estima que la mitad de las estrategias probadas no tiene ventaja (π0 = 0,51). Con ese modelo, la probabilidad media de que una aprobada tenga Sharpe verdadero positivo es de 0,71 en el control y 0,76 en la mesa. La predicción para la ventana era que el 58% de las aprobadas terminara con retorno positivo, contra el 53% de las rechazadas.

## Resultados: test hacia adelante (B2)

Contrastes pre-registrados, cada uno en la ventana propia de cada estrategia: unos 154 días hábiles en la mayoría de las aprobadas del control y 50 en las de la mesa.

1. **Predicción de B1.**
   - Terminaron con retorno positivo el 47,1% de las aprobadas del control (IC 41,7–52,5%) y el 24,6% de las de la mesa (17,2–33,2%).
   - La predicción del 58% queda fuera de ambos intervalos.
   - La probabilidad de B1 no anticipa el desempeño hacia adelante: Spearman ρ = −0,04.
2. **Aprobadas contra rechazadas.**
   - En el control, las aprobadas superan apenas a las rechazadas (p = 0,013).
   - En la mesa no (p = 0,997): sus rechazadas rindieron mejor que sus aprobadas.
3. **Mesa contra control.** Las aprobadas de la mesa rindieron peor (t mediano −0,68 contra −0,10; p = 3 × 10⁻⁹). Esta comparación mezcla ventanas de distinto largo; ver la ventana común.
4. **Memorización.**
   - Las 267 aprobadas sobre oro, bitcoin o Nasdaq 100 rindieron peor que el resto (t mediano −0,41 contra −0,04; p = 5 × 10⁻⁷).
   - Es el patrón esperado si parte de su ventaja dependía de conocer el período. También es compatible con un mal momento de esos tres activos en la ventana.
5. **Cartera contra benchmark.**
   - La cartera a pesos iguales del control tuvo un Sharpe de −0,31 contra 0,90 del benchmark, a igual volatilidad; la diferencia es de −1,21 (IC −3,66 a 1,05).
   - La de la mesa tuvo −3,30 contra −1,58; la diferencia es de −1,73 (IC −4,26 a 2,31).
   - Ninguna supera a su benchmark, aunque los intervalos son anchos.

**Ventana común (secundario, decidido después de ver los resultados).** El pre-registro suponía que casi todas las series terminaban el 18 de septiembre; en el control no era así. Restringido a las barras del 19 de septiembre al 27 de noviembre para todas las estrategias:
- cerraron en positivo el 34,9% de las aprobadas del control, el 24,6% de las de la mesa, y el 33% de las rechazadas de cada brazo;
- las aprobadas no superan a las rechazadas en ningún brazo (control p = 0,14; mesa p = 0,997);
- la mesa sigue por debajo del control (p = 0,003);
- las celdas de oro, bitcoin y Nasdaq 100 siguen por debajo del resto (p = 6 × 10⁻⁷).

## Lectura

Lo aprobado no se sostiene fuera del período del experimento.

- **La deflación estricta ya lo anticipaba:** de las aprobadas de H1, solo una por brazo supera la vara de Harvey, Liu y Zhu.
- **La contracción bayesiana fue demasiado optimista.** Supone pruebas independientes, y el test hacia adelante muestra un factor común fuerte: aprobadas y rechazadas cayeron juntas en la ventana.
- **La ventaja de la mesa en la tasa de aprobación no se traduce en ventaja hacia adelante.** Sus aprobadas, concentradas en oro, bitcoin y Nasdaq 100, rindieron peor que las del control y peor que sus propias rechazadas.
- **Es la evidencia más directa de la tesis sobre "cuánto es real".** Para una fábrica de estrategias, la tasa de aprobación mide la capacidad de encontrar lo que el laboratorio premia, no la de encontrar ventaja.

**Limitaciones:**
- La ventana es corta, unas 10 semanas en la común.
- Hay un solo régimen de mercado.
- No se modelan swap ni deslizamiento, que solo empeorarían los resultados.
- Una parte de la ventana del control (hasta el 23 de octubre) ya se había publicado en el catálogo web, aunque sin influir en ninguna decisión.

## Conclusiones (H4)

**H4 se rechaza.** La parte de las aprobadas que la deflación bayesiana predecía como real no se confirma hacia adelante:
- las aprobadas no superan a las rechazadas de forma consistente;
- las carteras no superan al benchmark pasivo.

La deflación por pruebas múltiples al estilo de Harvey, Liu y Zhu (2016) fue la que mejor anticipó el resultado. El hallazgo coincide con Liu et al. (2026): al corregir por la cantidad de pruebas, casi nada de lo que encuentra un LLM sobrevive.
