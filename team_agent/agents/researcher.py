"""[2] Researcher — genera las ideas de estrategia de cada sesión.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md §4.[2], con el
cambio de decisions/0007.

NO FILTRA POR LOS VETOS ACUMULADOS — Y ESO ES UN CAMBIO DE ESPECIFICACIÓN
    El diseño original decía que el Researcher lee la Team Memory y descarta las
    ideas ya vetadas. El repo preview implementó exactamente eso y tuvo que
    revertirlo: las prohibiciones se acumulaban, el espacio de búsqueda se
    estrechaba solo, y el sistema dejó de producir (~10 aprobadas perdidas en
    tres sesiones).

    Para la tesis el argumento es más fuerte que el de throughput. El auto-veto
    semántico es **dependiente del modelo**: Claude, GPT y Kimi contraerían su
    espacio de búsqueda a ritmos distintos, así que parte de la diferencia
    medida entre equipos sería diferencia de autocensura y no de calidad. Eso es
    un confound, no una característica.

    Los vetos se le pasan como **contexto de solo lectura**. Puede proponer una
    variante de algo ya vetado si lo cree justificado; los gates decidirán.

LA AUTOCENSURA SE MIDE EN VEZ DE IMPONERSE
    Se cuenta cuántas de las ideas propuestas se parecen a algo ya vetado. Esa
    tasa, por equipo, pasa de confound invisible a resultado reportable.

EL ÚNICO FILTRO MECÁNICO ES EL DEDUPLICADO EXACTO
    Determinista e idéntico entre equipos: misma firma normalizada, misma idea.
    No juzga parecidos, solo repeticiones literales.

LAS IDEAS SE PIDEN POR LOTES
    Medido contra Kimi: cada idea cuesta ~1.600 tokens de salida y ~50 segundos.
    Pedir las quince de una vez son ~24.000 tokens en una sola respuesta, con
    riesgo de agotar el límite de salida o el tiempo de espera.

    Se piden en lotes, y a cada lote se le dice qué se propuso en los
    anteriores para que no repita. El troceado es nuestro, no del proveedor, así
    que es idéntico para los cuatro equipos.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from team_agent.agents.coder import LLMClient
from team_agent.data.sources import IDEAS_PER_SESSION, RESEARCHER_SOURCES, WEB_IDEA_RATIO
from team_agent.llm.structured import ask_structured
from team_agent.agents.motivos import motivo_para_el_equipo
from team_agent.config.mercado_disponible import (
    describe_universo,
    instrumentos_validos,
)
from team_agent.config.memoria import (
    MODO_POR_DEFECTO, ModoMemoria, ve_reglas, ve_terreno, ve_vetos)
from team_agent.schemas.memory import TeamMemory
from team_agent.schemas.orchestrator import OrchestratorOutput
from team_agent.schemas.strategy import StrategyIdea

_NO_ALFANUM = re.compile(r"[^a-z0-9]+")

# Ideas por llamada. Con lotes mayores se agota el límite de salida; con lotes
# menores se paga el prompt demasiadas veces.
BATCH_SIZE = 5

# Margen admitido sobre el split web/propias antes de considerar que el modelo
# ignoró la instrucción.
SOURCE_QUOTA_TOLERANCE = 0.15

# Lotes de más que se toleran antes de rendirse. Sin esta cota, un modelo que
# devuelve siempre lo mismo deja el bucle girando para siempre: las ideas se
# descartan por duplicadas, el contador no avanza y la respuesta nunca está
# vacía. Colgaría la sesión sin dar señal.
MAX_EXTRA_BATCHES = 3

# Marcas con las que una idea se declara de cosecha propia.
_SELF_GENERATED = ("self-generated", "self generated", "propia", "generada")


class IdeaBatch(BaseModel):
    """Envoltorio para pedir varias ideas en una sola respuesta."""

    ideas: list[StrategyIdea] = Field(description="lista de ideas de estrategia")


def instrumentos_no_disponibles(idea) -> list[str]:
    """Los símbolos que la idea declara y no están en el universo.

    Es un filtro **mecánico**, como el deduplicado: no juzga la idea, solo
    comprueba que apunta a datos que existen. Idéntico para los cuatro equipos.
    """
    validos = instrumentos_validos()
    return sorted(s for s in idea.instruments if s.lower() not in validos)


@dataclass
class ResearcherResult:
    ideas: list[StrategyIdea] = field(default_factory=list)
    duplicates_dropped: int = 0
    similar_to_vetoed: int = 0
    # Ideas descartadas por apuntar a instrumentos que no tenemos. Se cuenta en
    # lugar de silenciarse: si un equipo propone sistematicamente estrategias
    # inejecutables sobre nuestro universo, eso es un resultado sobre el
    # modelo, no ruido operativo (decisions/0036).
    off_universe_dropped: int = 0
    format_failures: int = 0
    # Con asignador (H3, decisions/0185): ideas descartadas por no caer en su celda,
    # y celdas que no se cubrieron tras los lotes de reposición.
    fuera_de_celda: int = 0
    celdas_sin_cubrir: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.ideas)

    @property
    def n_self_generated(self) -> int:
        return sum(1 for i in self.ideas if is_self_generated(i))

    @property
    def web_ratio(self) -> float:
        """Fracción de ideas apoyadas en una fuente externa.

        Se MIDE, no se impone. El split 70/30 del diseño es una instrucción del
        prompt, y sin comprobarlo "70% web" sería lo que el modelo hubiera
        sentido. Como los cuatro equipos reciben la misma instrucción, cuánto
        se desvía cada uno es a su vez un dato comparable.
        """
        if not self.ideas:
            return 0.0
        return 1 - self.n_self_generated / len(self.ideas)

    @property
    def meets_source_quota(self) -> bool:
        """¿Se acerca la mezcla al split pedido? Tolerancia de un 15%."""
        return abs(self.web_ratio - WEB_IDEA_RATIO) <= SOURCE_QUOTA_TOLERANCE


def signature(idea: StrategyIdea) -> str:
    """Firma normalizada para el deduplicado exacto.

    Incluye la lógica, no el nombre: dos ideas con el mismo par de condiciones
    y el mismo timeframe son la misma idea aunque se llamen distinto.
    """
    partes = [idea.type, idea.timeframe, idea.entry_condition, idea.exit_condition]
    texto = _NO_ALFANUM.sub("", "|".join(p.lower().strip() for p in partes))
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()[:16]


def is_self_generated(idea: StrategyIdea) -> bool:
    """¿La idea es propia del modelo o se apoya en una fuente externa?

    El criterio es textual y por tanto idéntico entre equipos: una fuente que
    no se declara como propia cuenta como externa.
    """
    fuente = idea.source.strip().lower()
    return not fuente or any(marca in fuente for marca in _SELF_GENERATED)


def resembles_vetoed(idea: StrategyIdea, memory: TeamMemory) -> bool:
    """¿Se parece a algo ya vetado? Solo para MEDIRLO, nunca para filtrar.

    El criterio es deliberadamente grueso —mismo tipo de estrategia— porque un
    juicio fino de parecido lo tendría que hacer un modelo, y entonces la
    medida dejaría de ser comparable entre equipos.
    """
    return any(v.strategy_type == idea.type for v in memory.vetoed_strategies)


def build_prompt(
    orchestrator_output: OrchestratorOutput,
    memory: TeamMemory,
    before_date: str,
    n_ideas: int = IDEAS_PER_SESSION,
    already_proposed: list[str] | None = None,
    modo_memoria: ModoMemoria = MODO_POR_DEFECTO,
    terreno: str | None = None,
    celdas: list | None = None,
) -> str:
    """Idéntico para los cuatro equipos (decisions/0004).

    `modo_memoria` es el eje del ablation: decide qué mitades de la memoria
    llegan al prompt. Con `sin_memoria` no llega ninguna y cada sesión
    empieza de cero (decisions/0078).
    """
    n_web = round(n_ideas * WEB_IDEA_RATIO)

    if memory.vetoed_strategies and ve_vetos(modo_memoria):
        vetadas = "\n".join(
            f"  - {v.strategy_name} ({v.strategy_type}) en {v.scope.get('symbol', '?')} "
            f"{v.scope.get('timeframe', '?')}: "
            f"{motivo_para_el_equipo(v.veto_reason, texto_libre=not v.auto_veto_triggered)}"
            for v in memory.vetoed_strategies[-15:]
        )
        bloque_vetos = f"""
YA RECHAZADAS ANTES (contexto, NO prohibiciones)
{vetadas}

Cada rechazo se aplicó a esa combinación concreta de idea, activo y timeframe.
Si crees que una variante merece probarse igualmente, propónla: los controles
automáticos decidirán. No descartes una familia entera porque un caso suyo
fallara.
"""
    else:
        bloque_vetos = ""

    if memory.design_rules and ve_reglas(modo_memoria):
        reglas = "\n".join(
            f"  - {'[REFUTADA POR LA PROPIA BASE APROBADA] ' if r.refuted_by_own_base else ''}"
            f"{r.pattern}"
            for r in memory.design_rules
        )
        bloque_reglas = f"\nLO APRENDIDO HASTA AHORA\n{reglas}\n"
    else:
        bloque_reglas = ""

    # El mapa de terreno (decisions/0148). Va tras las reglas y antes de los
    # vetos: de lo general —qué aprendió el equipo y dónde ha mirado— a lo
    # concreto —qué cayó hace poco—. Fuera de los brazos que lo ven no entra, y
    # en `completa` el prompt queda byte a byte el de siempre: es la cola de
    # comparación del control.
    if terreno and ve_terreno(modo_memoria):
        bloque_terreno = f"\n{terreno}\n"
    else:
        bloque_terreno = ""

    if already_proposed:
        propuestas = "\n".join(f"  - {n}" for n in already_proposed)
        bloque_previas = (
            "\nYA PROPUESTAS EN ESTA SESIÓN (no las repitas ni las reformules)\n"
            f"{propuestas}\n"
        )
    else:
        bloque_previas = ""

    # Las celdas que sorteó el asignador (H3, decisions/0185). Sin asignador el
    # bloque es vacío y el prompt queda byte a byte el de siempre.
    if celdas:
        from team_agent.agents.asignador import describir_celda

        pedidas = "\n".join(
            f"  Idea {k}: {describir_celda(c)}." for k, c in enumerate(celdas, 1))
        bloque_celdas = (
            "\nDÓNDE VA CADA IDEA (obligatorio)\n"
            "  Cada idea tiene asignada una zona de búsqueda: una familia de estrategia,\n"
            "  un instrumento y un marco temporal. Una idea que no respete la suya se\n"
            "  descarta sin evaluarse.\n"
            f"{pedidas}\n"
        )
    else:
        bloque_celdas = ""

    return f"""Propón {n_ideas} ideas de estrategia de trading.

{describe_universo()}

CONTEXTO DE LA SESIÓN
  Modo: {orchestrator_output.mode}
  {orchestrator_output.context_brief}
  Foco sugerido: {orchestrator_output.focus_hint}
{bloque_reglas}{bloque_terreno}{bloque_vetos}{bloque_previas}{bloque_celdas}
ORIGEN DE LAS IDEAS
  Alrededor de {n_web} deberían apoyarse en enfoques documentados públicamente
  (marca `source` con la referencia). El resto pueden ser propias, marcadas como
  "self-generated".

  Fuentes de referencia habituales en este campo:
{chr(10).join(f"    {s}" for s in RESEARCHER_SOURCES[:6])}

  IMPORTANTE: no uses información posterior a {before_date}. La estrategia se
  evaluará sobre datos que empiezan en esa fecha, y conocer lo que pasó después
  invalidaría el experimento.

QUÉ DEBE TENER CADA IDEA
  Condiciones de entrada y salida expresables como reglas sobre precio y
  volumen, calculables con datos disponibles en el momento de operar.
  Como máximo 5 parámetros libres.
  En `param_hints`, para cada parámetro libre, una lista con los valores que
  consideres razonables. Es la grilla que se va a optimizar: el código tendrá
  que declarar un parámetro con ese MISMO nombre y un rango que cubra esos
  valores, así que ponlos solo donde de verdad tengas un criterio.

Busca variedad: {n_ideas} versiones de la misma idea valen menos que {n_ideas}
enfoques distintos."""


def _sin_traza(_: str) -> None:
    """Por defecto el agente no traza: quien lo llama decide si quiere verlo."""


def run_researcher(
    orchestrator_output: OrchestratorOutput,
    memory: TeamMemory,
    llm: LLMClient,
    before_date: str,
    evaluated_signatures: set[str] | None = None,
    n_ideas: int = IDEAS_PER_SESSION,
    batch_size: int = BATCH_SIZE,
    trace=_sin_traza,
    modo_memoria: ModoMemoria = MODO_POR_DEFECTO,
    terreno: str | None = None,
    celdas: list | None = None,
) -> ResearcherResult:
    """Pide las ideas de la sesión y aplica solo el deduplicado exacto.

    `evaluated_signatures` son las firmas de todo lo ya evaluado por el equipo:
    aprobado, dormante o vetado. Repetir literalmente una idea ya probada no
    aporta información.

    `celdas` (H3, decisions/0185): una celda por idea, sorteada por el asignador. Cada
    lote pide las que faltan; una idea que no cae en ninguna de las pedidas se
    descarta, y su celda vuelve a pedirse en los lotes de reposición.
    """
    if celdas is not None and len(celdas) != n_ideas:
        raise ValueError(f"{len(celdas)} celdas para {n_ideas} ideas")
    pendientes = list(celdas) if celdas is not None else None
    fuera_de_celda = 0
    vistas = set(evaluated_signatures or set())
    nuevas: list[StrategyIdea] = []
    duplicadas = 0
    fuera_de_universo = 0
    fallos = 0

    # Cota dura de llamadas: las necesarias más un margen para reponer
    # duplicados.
    max_lotes = -(-n_ideas // batch_size) + MAX_EXTRA_BATCHES
    trace(f"objetivo {n_ideas} ideas, en lotes de {batch_size} "
          f"(hasta {max_lotes} llamadas)")

    for lote in range(1, max_lotes + 1):
        if len(nuevas) >= n_ideas:
            break
        faltan = min(batch_size, n_ideas - len(nuevas))
        pedidas = pendientes[:faltan] if pendientes is not None else None
        trace(f"lote {lote}/{max_lotes}: pidiendo {faltan}... "
              f"({len(nuevas)}/{n_ideas} conseguidas)")
        resultado = ask_structured(
            llm,
            build_prompt(
                orchestrator_output,
                memory,
                before_date,
                faltan,
                already_proposed=[i.name for i in nuevas],
                modo_memoria=modo_memoria,
                terreno=terreno,
                celdas=pedidas,
            ),
            IdeaBatch,
        )
        fallos += resultado.format_failures
        if not resultado.ok:
            # Un lote fallido no anula la sesión: se devuelve lo conseguido.
            trace(f"lote {lote}: sin respuesta utilizable, se corta con "
                  f"{len(nuevas)} ideas")
            break

        nuevas_del_lote = 0
        for idea in resultado.value.ideas:
            fuera = instrumentos_no_disponibles(idea)
            if fuera or not idea.instruments:
                fuera_de_universo += 1
                trace(f"    fuera del universo ({', '.join(fuera) or 'sin instrumento'}): "
                      f"{idea.name[:44]}")
                continue

            celda = None
            if pedidas is not None:
                from team_agent.agents.asignador import cumple

                celda = next((c for c in pedidas if cumple(idea, c)), None)
                if celda is None:
                    fuera_de_celda += 1
                    trace(f"    fuera de su celda [{idea.type} {', '.join(idea.instruments)} "
                          f"{idea.timeframe}]: {idea.name[:40]}")
                    continue

            firma = signature(idea)
            if firma in vistas:
                duplicadas += 1
                trace(f"    duplicada: {idea.name[:58]}")
                continue
            vistas.add(firma)
            if celda is not None:
                pedidas.remove(celda)
                pendientes.remove(celda)
            nuevas.append(idea)
            nuevas_del_lote += 1
            trace(f"    + {idea.name[:48]} [{idea.type}] "
                  f"-> {', '.join(idea.instruments)} {idea.timeframe}")

        trace(f"lote {lote}: {nuevas_del_lote} nuevas, "
              f"{len(resultado.value.ideas) - nuevas_del_lote} descartadas "
              f"-> {len(nuevas)}/{n_ideas}")

        if not resultado.value.ideas:
            trace("el modelo dejo de producir ideas; no se insiste")
            break  # el modelo dejó de producir; no insistir

    return ResearcherResult(
        ideas=nuevas[:n_ideas],
        duplicates_dropped=duplicadas,
        off_universe_dropped=fuera_de_universo,
        similar_to_vetoed=sum(1 for i in nuevas[:n_ideas] if resembles_vetoed(i, memory)),
        format_failures=fallos,
        fuera_de_celda=fuera_de_celda,
        celdas_sin_cubrir=list(pendientes or []),
    )
