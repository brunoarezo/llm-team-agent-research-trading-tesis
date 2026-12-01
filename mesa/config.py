"""Constantes de la mesa autónoma (decisions/0126, 0127).

Lo que cambia respecto del control está aquí y en ningún otro sitio. El
laboratorio usa las constantes de `team_agent/config/settings.py` tal cual.
"""
from __future__ import annotations

from team_agent.config.settings import MAX_IDEAS_EN_PARALELO, N_IDEAS_MEJORADAS

EQUIPO = "claude-mesa"
DIRECTORIO_POR_DEFECTO = "mesa/experiment-mesa"

# 20 ideas del Researcher + 3 del Mejorador: el máximo de configuraciones que
# el control juzga por sesión. Un envío = una idea que atraviesa _process_idea.
PRESUPUESTO = 20 + N_IDEAS_MEJORADAS

# El control corre 4 ideas a la vez; la mesa no puede correr más.
ENVIOS_EN_PARALELO = MAX_IDEAS_EN_PARALELO

# Tamaño del lote que el Investigador propone por ronda.
LOTE_MIN, LOTE_MAX = 5, 8

MODELO_LIDER = "claude-opus-5"
MODELO_SUBAGENTES = "claude-opus-5"
MODELO_JUICIO = "claude-opus-5"
MODELO_CODER = "claude-sonnet-5"

# Topes en función del presupuesto `p` (decisions/0158). Medido en el humo
# (P=6): 7,7-10 turnos del Líder y 8-21 minutos por envío. Solo `max_turnos`
# es duro (va a `--max-turns`); lotes, hipótesis y subagentes son blandos y se
# dicen en el encargo de la sesión (`agentes.topes_de_la_sesion`).
def max_lotes(p: int) -> int:
    return -(-p // 4)                      # ceil(p / 4)


def max_hipotesis_evaluadas(p: int) -> int:
    return 2 * p


def max_subagentes(p: int) -> int:
    return 4 * p + 8


def max_turnos(p: int) -> int:
    return 8 * p + 40


def timeout_s(p: int) -> int:
    return (12 * p + 40) * 60              # 23 -> 5 h 16; 6 -> 1 h 52


# Fichas nuevas que un Escéptico puede pedir por encargo: el resto viene
# pegado por el Líder (la misma ficha llegó a pedirse 15 veces por sesión).
MAX_FICHAS_POR_ENCARGO = 4

# Plazo que el CLI le da a UNA llamada de herramienta MCP. `enviar_al_laboratorio`
# atraviesa el laboratorio entero (Coder, Optimizer, 25 ensayos, gates,
# Challenger ∥ Evaluator, Risk Manager) y con el semáforo lleno además espera
# turno: el defecto del CLI la cortaría a mitad de camino y el envío quedaría
# gastado sin respuesta para el Líder.
MCP_TOOL_TIMEOUT_MS = 90 * 60 * 1000

# Agentes que el CLI trae de fábrica y tienen herramientas de archivo y shell.
# Se niegan uno a uno: en el spike, sin negarlos, el Líder llegó a un subagente
# con PowerShell. Si el CLI estrena uno nuevo, el driver lo detecta en
# `system/init` y aborta (AislamientoRoto).
AGENTES_INTEGRADOS = ("claude", "Explore", "general-purpose", "Plan",
                      "statusline-setup", "claude-code-guide")

HERRAMIENTAS_NEGADAS = ("Read", "Write", "Edit", "MultiEdit", "NotebookEdit", "Bash",
                        "PowerShell", "Glob", "Grep", "WebFetch", "WebSearch", "Skill")

# La semilla de la mesa v2 (decisions/0151): de qué base y de qué equipo hereda
# la mesa su memoria y el mapa de terreno al arrancar el tramo v2, para que los
# dos brazos vean lo mismo el primer día y diverjan después.
#
# El tercer elemento es S0, la última sesión v1 del control. `None` = se deriva
# al sembrar (`sembrar.ultima_sesion_v1`) y queda fijada en
# `memory/v2/semilla.json` de la mesa: S0 no existe hasta que el control
# arranque el tramo v2, así que no se puede escribir aquí a mano sin adivinar.
#
# Las rutas son relativas a la raíz del repo: la semilla se corre desde el
# checkout principal, donde viven `experiment-claude/` y `mesa/experiment-mesa/`.
TERRENO_BASE: tuple[str, str, int | None] = ("experiment-claude/experiment.db", "claude-cli", None)
MEMORIA_BASE_DIR = "experiment-claude"

# La grilla `param_hints` es lo que el laboratorio optimiza tal cual (el Coder
# la respeta desde la Parte A). Se valida en la frontera, antes de gastar un
# envío: en el humo llegaron notas, claves con "_" delante y escalares
# (decisions/0157).
PARAM_HINTS_MAX_CLAVES = 5          # = parámetros libres que admite el laboratorio
PARAM_HINTS_MIN_VALORES = 2         # con uno solo no hay nada que optimizar
PARAM_HINTS_MAX_VALORES = 6         # 25 ensayos no recorren más que eso por eje
