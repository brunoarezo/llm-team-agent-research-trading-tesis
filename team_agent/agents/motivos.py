"""Qué parte de un motivo de veto puede volver al generador de ideas.

EL PROBLEMA
    Los gates se calculan sobre el tramo que NO se usó para ajustar, así que
    sus resultados llevan información de ese tramo: "Sharpe -0,63 al doble de
    costes", "DSR 0,04", "monkey p=0,52".

    Esos motivos se le enseñaban al Researcher a través de la memoria del
    equipo. En una sesión suelta es inocuo; acumulado sobre decenas, el
    generador de ideas habría visto el desempeño fuera de muestra de cientos de
    estrategias sobre el mismo período fijo, y podría aprender qué funciona
    *ahí* — que es exactamente el sobreajuste que la partición existe para
    impedir, solo que a nivel de sistema en lugar de por estrategia
    (decisions/0049).

QUÉ SE DEJA PASAR, Y POR QUÉ ESE CRITERIO
    La regla es el ORIGEN DEL DATO, no la etapa en la que murió la idea: pasa
    todo lo que se mide sobre el tramo de ajuste o sobre la estructura del
    código, porque de eso el equipo sí debe aprender.

    - código que no compila, contrato incumplido, señales que no disparan,
      parámetros muertos;
    - el óptimo pegado al borde del rango declarado, un entorno frágil, un
      vecindario que no se pudo sondear;
    - no operar lo suficiente sobre ese instrumento y timeframe, y la mitad
      del piso de evidencia que se mide en el tramo de ajuste;
    - la ausencia de meseta en la malla del optimizador, que es toda ella del
      tramo de ajuste;
    - que el Sharpe no sobreviva al sesgo de selección. El Deflated Sharpe se
      calcula sobre `retornos_ajuste` desde decisions/0052: es un dato del
      tramo de ajuste y estaba oculto por descuido de esta lista;
    - que el edge no sobreviva al doble de costes EN EL TRAMO DE AJUSTE
      (decisions/0143), que es distinto del gate homónimo sobre evaluación;
    - un stop declarado que no llegó a dispararse nunca, medido sobre `bt_is`.

QUÉ SE CORTA
    Lo que solo se sabe evaluando: el estrés de costes del tramo de
    evaluación, el monkey test, la comparación con la referencia, el dictamen
    del Challenger —que razona sobre todo lo anterior— y el conteo de
    operaciones del tramo de evaluación.

    El texto libre de los jueces se corta POR ORIGEN, no por marcas: el
    fragmento del auto-veto del Challenger y todo lo que le sigue, y el motivo
    entero de un Risk Manager consultado (parámetro `texto_libre`). Un modelo
    que vio el tramo de evaluación puede escribir cualquier marca de la lista
    blanca junto a una cifra de ese tramo.

    El equipo se entera de que la idea cayó, pero no de qué número la mató.

POR QUÉ ADEMÁS HAY UNA PUERTA POR ETAPA
    Todo motivo con el que una idea cae en `coder` u `optimizer` se construye
    solo con el código y el tramo de ajuste. Eso no quiere decir que el tramo
    de evaluación no se haya tocado: el stop inerte (etapa `optimizer`) y el
    gate de costes en el ajuste (decisions/0143) se deciden DESPUÉS del
    backtest base de evaluación, que corre y se persiste; pero ningún motivo
    lo lee y ningún consumidor lo mira para una idea vetada. Su motivo pasa
    entero sin depender de que alguien acierte a añadir una marca cada vez
    que se escribe un mensaje nuevo, que es justo el fallo que esta revisión
    vino a arreglar.
"""

from __future__ import annotations

# Marcas de motivos que se miden sobre el tramo de AJUSTE o sobre el código.
# Se comparan en minúsculas, por substring, contra cada fragmento del veto.
_POR_SUBCADENA = (
    "falta la función",
    "falta param_space",
    "error de sintaxis",
    "no dispara nunca",
    "no cambian ninguna señal",
    "se cortó",
    "importación no permitida",
    "está mal especificado",       # óptimo mejor fuera del rango declarado
    "entorno frágil",
    "no opera lo suficiente",
    "resultó rentable",            # ninguna configuración rentable en ajuste
    "datos futuros",               # el scan corre sobre el tramo de ajuste
    "gira de una dirección",
    "generate_signals falló",
    "indicators falló",
    "se esperaban booleanos",
    "se esperaba una serie",
)

# Añadidas en decisions/0142. Cada una se eligió para NO casar con el texto
# viejo equivalente que sí lleva cifras del tramo de evaluación: "evidencia
# insuficiente: 11 IS / 13 OOS" y "el edge no sobrevive al doble de costes
# (Sharpe -0.63)". Hay un test por cada uno.
#
# Esta tupla se compara con `startswith` sobre el fragmento entero, no con
# `in` (ver `_es_visible`): una marca corta como "sesgo de selección" también
# aparecería dentro de texto libre del Challenger que solo la menciona de
# pasada (decisions/0049). El prefijo exacto evita ese falso positivo. Es una
# tupla aparte —no un slice de la de arriba— a propósito: así una marca nueva
# que se agregue del lado equivocado no cambia de comportamiento en silencio.
_POR_PREFIJO = (
    "el sharpe no sobrevive al sesgo de selección",  # DSR, que es del ajuste (0052)
    "no se pudo calcular el deflated sharpe",
    "sin meseta",                                # fracción de la malla del optimizador
    "evidencia insuficiente en el tramo de ajuste",
    "el stop declarado",                         # stop inerte sobre bt_is (0117)
    "el edge no sobrevive al doble de costes en el tramo de ajuste",  # gate nuevo (0143)
    "no se pudo sondear",
    "contrato incumplido",
    "código inválido",
)

# Unión de ambas, para quien solo quiera "¿esta marca está en la lista
# blanca?" sin importarle el modo de comparación (p. ej. introspección o
# tests de cobertura). La comparación real en `_es_visible` usa las dos tuplas
# de arriba por separado, nunca esta.
DERIVADOS_DEL_AJUSTE = _POR_SUBCADENA + _POR_PREFIJO

OCULTO = "descartada en la evaluación"

# Etapas cuyo motivo se construye solo con el código y el tramo de ajuste:
# cuando una idea muere ahí el motivo pasa entero. (El backtest base de
# evaluación puede haber corrido ya —stop inerte—, pero el motivo no lo lee.)
# Son literales a propósito: importar `session` desde aquí sería circular
# (`session` importa `mejorador`, que importa este módulo). El test
# `TestPorEtapa.test_las_etapas_son_las_constantes_de_session` los ata.
ETAPAS_DEL_AJUSTE = ("coder", "optimizer")


# Origen del texto libre de un juez. `auto_veto_challenger` lo añade SIEMPRE
# el último, tras los motivos puros de los gates, y su `key_argument` es texto
# del modelo que razonó viendo el tramo de evaluación: puede llevar cualquier
# marca vieja de `_POR_SUBCADENA` ("no opera lo suficiente", "datos futuros")
# junto a cifras de evaluación, y también ";". Por eso no se juzga por marcas:
# desde este fragmento, todo lo que sigue se oculta (revisión final, I1).
_PREFIJO_CHALLENGER = "el challenger la rechaza de plano"


def _es_visible(fragmento: str) -> bool:
    f = fragmento.lower()
    if any(m in f for m in _POR_SUBCADENA):
        return True
    return any(f.startswith(m) for m in _POR_PREFIJO)


def motivo_para_el_equipo(motivo: str | None, etapa: str | None = None, *,
                          texto_libre: bool = False) -> str:
    """Devuelve el motivo si es del tramo de ajuste; si no, uno genérico.

    Un veto suele llevar varios motivos encadenados con `;`. Basta con que uno
    provenga del tramo de evaluación para que ese fragmento se corte: se
    conservan los que sí puede ver y se resume el resto.

    `etapa` es `StrategyOutcome.dropped_at`. Con `coder` u `optimizer` el
    motivo pasa entero: todo motivo de esas etapas se construye solo con datos
    del código y del tramo de ajuste (decisions/0142).

    `texto_libre=True` lo pasa el llamador cuando el motivo lo escribió el
    Risk Manager consultado (`StrategyOutcome.risk_manager_consulted`, o un
    `VetoRecord` con `auto_veto_triggered=False`): es texto del modelo, que vio
    el tramo de evaluación, y se oculta entero sin mirar marcas. El auto-veto
    del Challenger no necesita el parámetro: se reconoce por su prefijo y se
    corta desde ahí hasta el final.
    """
    if not isinstance(motivo, str) or not motivo.strip():
        return OCULTO

    if texto_libre:
        return OCULTO

    if etapa in ETAPAS_DEL_AJUSTE:
        return motivo

    fragmentos = [f.strip() for f in motivo.split(";") if f.strip()]
    visibles = []
    for f in fragmentos:
        if f.lower().startswith(_PREFIJO_CHALLENGER):
            # Ni este fragmento ni los que le siguen: son el `key_argument`.
            break
        if _es_visible(f):
            visibles.append(f)
    if not visibles:
        return OCULTO
    if len(visibles) < len(fragmentos):
        # Cayó también por algo del tramo de evaluación: se dice que hubo más,
        # sin decir qué. Ocultarlo del todo daría una imagen incompleta de por
        # qué murió la idea.
        return "; ".join(visibles) + f"; {OCULTO}"
    return "; ".join(visibles)
