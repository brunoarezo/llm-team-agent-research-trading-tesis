"""Configuración no negociable del backtesting, el Optimizer y el veto automático.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md, secciones
4.[4] OPTIMIZER, 4.[5] EVALUATOR y 4.[7] RISK MANAGER, con las correcciones
de decisions/0009 y el pre-registro de decisions/0006.

PRE-REGISTRO: este módulo, junto con costs.py y los umbrales de
backtesting/validation.py, es la superficie congelada del experimento. Su hash
se estampa en cada fila de backtest_results. Cambiar cualquier valor de aquí
exige una ADR nueva y re-correr los 4 equipos desde la sesión 1 — nunca
parcialmente. Ver decisions/0006.
"""

from team_agent.config.gates import MIN_TRADES

# Idéntica para todos los equipos — no negociable.
BACKTEST_CONFIG = {
    "price_col": "Open",
    "price_shift": -1,  # open del bar siguiente (anti-lookahead)
    # Cada estrategia se backtestea al 100% de nocional: el drawdown medido es
    # el suyo y AUTO_VETO["min_max_drawdown"] es interpretable. El sizing real
    # lo aplica el HRP en la capa de portfolio (decisions/0009, defecto 1).
    "size": 1.0,
    "size_type": "percent",
    # Los costes son por instrumento, no un porcentaje plano — ver config/costs.py
    # (decisions/0005: el universo es FX, metales, energía, índices y crypto).
    "freq": None,  # lo fija el timeframe de la estrategia (intraday 15min-4h)
}

# Cuantas ideas se procesan a la vez dentro de una sesion.
#
# El Coder es el 72-88% del tiempo de una sesion, y son minutos de modelo
# razonando: 6.600 tokens de salida para producir ~130 lineas. No hay forma de
# acelerarlo sin cambiar el modelo o la tarea, que es justo lo que se mide.
# Procesar varias ideas a la vez si se puede, porque son independientes.
#
# NO ENTRA EN EL HASH DE PRE-REGISTRO, y la razon importa: este numero no
# cambia ningun resultado. Cada idea se procesa entera igual que en serie, los
# vetos se anotan en orden de idea y no de finalizacion, y el 429 por limite de
# tasa lo absorben los reintentos de LLMConfig. Es lo contrario del
# `timeout_seconds` que decisions/0009 elimino: aquel SI cambiaba resultados,
# porque una maquina cargada daba menos ensayos a la misma estrategia.
#
# Tiene que ser IGUAL para los cuatro equipos. Si a un proveedor se le
# permitieran mas llamadas concurrentes que a otro, el equipo con la cuota mas
# estrecha acumularia esperas y errores por su contrato de API, y eso acabaria
# contado como diferencia entre modelos.
MAX_IDEAS_EN_PARALELO = 4

# Fuente primaria de precios (decisions/0037). Dukascopy queda como control de
# robustez: correr una estrategia aprobada sobre ambas y documentar la
# divergencia sigue siendo el analisis previsto, con los papeles cambiados.
DATA_SOURCE = "broker"

# Última barra que puede ver el laboratorio al congelar una combinación POR PRIMERA VEZ
# (decisions/0185). Los parquet siguen creciendo con el seguimiento semanal, pero lo que
# vino después es la ventana del test hacia adelante: un brazo nuevo que congelara con
# todo lo disponible vería barras que la mesa y el control no vieron. Las combinaciones
# ya congeladas no cambian. No entra en `config_sha`: no cambia ninguna combinación
# que ya haya usado un brazo.
FECHA_FINAL_LABORATORIO = "2026-09-20T23:59"

# Partir en tres tramos —ajuste, validacion, prueba— o seguir con dos.
#
# Escrito y probado en decisions/0049, y DESACTIVADO a proposito mientras se
# depura. Con tres tramos la validacion dura 2 anos en vez de 4, asi que menos
# estrategias llegan al final, y ahora mismo lo que hace falta es justo lo
# contrario: que lleguen muchas para que los defectos del andamiaje se vean.
#
# Los pilotos NO se miden —nada de lo que corren entra en el analisis
# (decisions/0034)—, asi que el rigor de la particion no aporta nada aqui y si
# cuesta visibilidad.
#
# **Se activa antes de la corrida de produccion.** Ahi la cifra tiene que salir
# de datos que no participaron en ninguna seleccion, y eso solo lo da el tercer
# tramo. Entra en el hash de pre-registro, asi que el cambio queda visible en
# los datos.
TRES_TRAMOS = False

# Cuantas ideas caidas hacen falta para que el rol de mejora entre a trabajar.
#
# Existe porque de 93 ideas solo una fue aprobada, y el cuello de botella no
# son los gates —el 84% de las que llegan tienen Sharpe positivo tras costes—
# sino que el edge no es lo bastante fuerte. Generar mas ideas desde cero
# desperdicia lo aprendido: una ruptura que opera en lateral no necesita otra
# idea, necesita un filtro de tendencia (decisions/0050).
#
# Con 0 queda desactivado.
MEJORAR_TRAS_N_CAIDAS = 5

# Cuantas versiones nuevas pide en cada pasada.
N_IDEAS_MEJORADAS = 3

# Cuantas reglas de diseno pide el rol de aprendizaje al cerrar cada sesion.
#
# Existe porque `design_rules` se leia en el prompt del Researcher desde el
# principio y no lo escribia nadie: la memoria guardaba los fracasos uno a uno
# y nadie los generalizaba (decisions/0056). Con 0 queda desactivado.
N_REGLAS_POR_SESION = 3

# Cada cuantas sesiones se rehace el reparto del portfolio. Con 1 se rehace
# siempre; con 0 queda desactivado.
#
# El Portfolio Creator es determinista (HRP) y barato: lo unico que cuesta es
# leer los parquet de las aprobadas. Se rehace cada sesion porque el Sharpe del
# conjunto alimenta el modo exploracion/explotacion del Orchestrator, y con una
# cadencia mas larga ese modo trabajaria con un dato viejo (decisions/0068).
PORTFOLIO_CADA_N_SESIONES = 1

# Aprobadas minimas para que el reparto signifique algo. Con menos, HRP no
# tiene grupos que formar.
PORTFOLIO_MIN_ESTRATEGIAS = 3

OPTIMIZER_CONFIG = {
    # 25 y no 100: es el techo que soportan nuestros 4,2 años de in-sample según
    # el Teorema 2 (MinBTL) de Bailey, Borwein, López de Prado y Zhu (2014).
    # Con 100 ensayos harían falta 6,4 años de historia; con 25, 3,99.
    # Ver decisions/0019.
    "n_trials": 25,
    # Sin timeout: un límite de reloj hace que la misma estrategia reciba menos
    # trials en una máquina cargada y rompe la reproducibilidad
    # (decisions/0009, defecto 2).
    # Alineado con el piso del gate de evidencia, no con un numero suelto.
    #
    # Con 10, el optimizador gastaba sus 25 ensayos eligiendo entre
    # configuraciones que el gate iba a rechazar despues por no llegar a 50
    # operaciones: 38 de las 165 que llegaron a los gates (23%) murieron
    # exactamente asi, con una mediana de 34 operaciones. Los 25 backtests se
    # tiraban, y ademas la estrategia podia tener otra configuracion con mas
    # operaciones que nunca se llego a elegir (decisions/0072).
    #
    # Se comprueba solo en el tramo de ajuste: el conteo del tramo de
    # evaluacion no se puede mirar al optimizar sin romper la particion.
    "min_trades_insample": MIN_TRADES["default"],
    "metric": "sharpe_ratio",
    "max_params": 5,  # regularización anti-overfitting
}

# Si outsample_sharpe queda muy por debajo de insample_sharpe, hay overfitting.
# Se conserva; los gates nuevos de validation.py se suman como campos aparte
# (superset, no reemplazo — decisions/0006).
OVERFITTING_GAP_THRESHOLD = 0.5

# Criterios de veto automático (no requieren LLM).
AUTO_VETO = {
    "min_sharpe_ratio": 0.5,
    "min_max_drawdown": -0.20,
    "min_n_trades": 10,
    # overfitting_flag == True y challenger_verdict == "STRONG_REJECT" también vetan.
}

# Brazo de debate con el que corre la sesión (decisions/0095). Vive aquí, y no
# solo como argumento del runner, para que entre en el hash del pre-registro:
# el modo decide qué estrategias se aprueban.
DEBATE_MODE: str = "una_pasada"

# Eje de stop loss (decisions/0117). Igual que DEBATE_MODE: el runner lo
# sobrescribe con el brazo elegido, y entra en config_sha para que una sesión
# con stop sea distinguible de una sin él.
from team_agent.config.stops import MODO_POR_DEFECTO as _STOP_POR_DEFECTO

STOP_MODE: str = _STOP_POR_DEFECTO

# Tope de la distancia de stop, en múltiplos de ATR.
#
# Sale de medir el comportamiento del optimizador sobre las 29 estrategias que
# ya declaraban un stop: 10 de 29 lo eligieron en el tercio más ancho de su
# rango, varias en el 96-98%, donde el stop es decorativo. Un stop casi siempre
# baja el Sharpe dentro de muestra porque también corta ganadoras, así que el
# optimizador tiene incentivo a ensancharlo hasta volverlo inocuo.
#
# Es un juicio, no una medición, y por eso entra en el hash pre-registrado.
STOP_ATR_MAX = 3.0

# Ventana del ATR con el que se mide la distancia. Fija por el contrato: si la
# eligiera la estrategia sería un eje de búsqueda más, y el stop dejaría de ser
# comparable entre estrategias.
STOP_ATR_N = 14

# ML #2 Strategy Pre-filter.
PRE_FILTER_MIN_EXAMPLES = 30  # ejemplos mínimos en Team Memory para activarlo
PRE_FILTER_APPROVAL_THRESHOLD = 0.25  # descarta ideas con P(aprobación) < 25%

# Portfolio Creator / HRP.
HRP_MIN_WEIGHT = 0.05  # por debajo de esto, la estrategia pasa a dormante
HRP_MAX_WEIGHT = 0.30  # concentración máxima por estrategia

# Team Memory: cota dura de la memoria normativa (decisions/0007).
DESIGN_RULES_MAX = 40

# --- Mapa de terreno y desalojo por cobertura (decisions/0148, 0149) ---------
#
# NO ENTRAN EN EL HASH DE PRE-REGISTRO, por la misma razón que
# MAX_IDEAS_EN_PARALELO: ninguna cambia qué estrategias se aprueban. Deciden
# cuánto texto ve quien propone y qué regla sale cuando la memoria se llena;
# el brazo queda estampado en `sessions.memory_mode`, no en `config_sha`.
# `decision_relevant_config()` es una lista blanca explícita, así que añadir
# constantes aquí no toca el hash — hay un test que lo fija.

# Cuántas celdas del mapa se listan en la capa "más probadas". Con las 1.021
# celdas prefijo x simbolo x timeframe el bloque sería ilegible; con familias
# (~10) y pares por clase de activo quedan 619, y 156 tienen 10 envíos o más.
MAX_CELDAS_TERRENO = 20

# Envíos mínimos para que una celda merezca una línea propia. Por debajo, la
# tasa de aprobación de la celda es ruido de muestra chica.
MIN_ENVIOS_CELDA = 10

# Hasta cuántos envíos cuenta como "poco o nada explorado".
SIN_EXPLORAR_MAX = 4

# Cuántas reglas recientes quedan protegidas del desalojo. Sin este cupo, una
# regla nace y muere en la misma sesión sin llegar a acumular cobertura, y la
# memoria vuelve a congelarse en lo viejo (decisions/0149).
REGLAS_RECIENTES = 12

# Ventana, en sesiones, sobre la que se mide si el ámbito de una regla sigue
# recibiendo envíos. Una regla cuyo ámbito lleva 30 sesiones sin un solo envío
# está dormida: no puede estar guiando nada.
VENTANA_COBERTURA = 30

# Embargo entre el in-sample y el out-of-sample, en barras (decisions/0018).
# López de Prado sugiere del orden del 1% de la muestra; debe cubrir el
# horizonte de mantenimiento más largo que una estrategia pueda tener, para que
# ninguna operación se solape entre tramos.
EMBARGO_FRACTION = 0.01

# Umbral del Deflated Sharpe Ratio. Es una probabilidad, no un ratio: exige un
# 95% de confianza en que el edge no es un artefacto de haber probado muchas
# configuraciones.
MIN_DEFLATED_SHARPE = 0.95

# Versión del laboratorio (decisions/0141). Los dos brazos la comparten: es el
# mismo código el que juzga en el control y en la mesa.
#
#   1 — todas las sesiones previas del control y las 6 de humo de la mesa.
#   2 — lista blanca de motivos por origen del dato, estrés de costes que veta
#       en el tramo de ajuste, métricas de ajuste en el outcome, param_hints
#       verificados, coste visible y walk-forward calculado.
#
# Los cambios de gates ya mueven el `config_sha` por su cuenta; esto lo hace
# legible: un revisor ve dos grupos en `SELECT DISTINCT config_sha FROM sessions`
# y sabe cuál es cuál sin diffear dos diccionarios.
LAB_VERSION = 2
