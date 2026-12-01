"""Rol de mejora: coge una idea que cayó y propone una versión mejor.

QUÉ RESUELVE
    De 93 ideas, una aprobada. El cuello de botella no son los gates —el 84%
    de las que llegan tienen Sharpe positivo tras costes— sino que **el edge no
    es lo bastante fuerte** para sobrevivir a la corrección por haber probado 25
    configuraciones.

    Generar más ideas desde cero desperdicia lo aprendido: una estrategia de
    ruptura que opera en lateral no necesita otra idea, necesita un filtro de
    tendencia. Eso es lo que hace un quant y lo que este rol hace.

LO QUE PUEDE VER, Y POR QUÉ ES LA DECISIÓN CENTRAL
    **Solo el tramo de ajuste y la estructura del código.** Nunca los
    resultados del tramo con el que se juzga.

    Si viera que "el Sharpe fuera de muestra fue 0,4", la mejora quedaría
    ajustada a ese tramo y dejaría de ser una evaluación honesta para la
    versión nueva. Es la misma fuga que decisions/0049 cerró en el Researcher,
    y aquí sería peor: el Researcher solo ve motivos, el mejorador vería el
    código y podría afinarlo contra un resultado concreto.

    Lo que sí ve: el código, los parámetros elegidos, el Sharpe y las
    operaciones **en el tramo de ajuste**, el ancho de la meseta, la tabla de
    ensayos del optimizador y el motivo saneado. Con eso se diagnostica de
    sobra: si en ajuste dio 1,8 y la meseta es del 20%, el problema es
    sobreajuste; si dio 0,3, el problema es que no hay edge.

LA VERSIÓN MEJORADA ES UNA IDEA NUEVA
    No hereda nada de la original: se evalúa entera, con sus propios 25 ensayos
    y sus propios gates, y cuenta como una hipótesis más.

    Lo contrario —refinar hasta que pase, reutilizando el presupuesto— es
    minería de datos de manual: con suficientes intentos siempre acabas
    encontrando algo, y el Deflated Sharpe resultante sería mentira porque no
    contaría los intentos.

    La consecuencia se asume: mejorar cuesta lo mismo que proponer de cero. Lo
    que se gana no es tiempo, es **calidad de la hipótesis**.
"""

from __future__ import annotations

from dataclasses import dataclass

from team_agent.agents.coder import LLMClient
from team_agent.agents.motivos import motivo_para_el_equipo
from team_agent.llm.structured import ask_structured
from team_agent.schemas.strategy import StrategyIdea


@dataclass(frozen=True)
class Diagnostico:
    """Lo que se sabe de una idea caída, SIN mirar el tramo de evaluación."""

    idea: StrategyIdea
    codigo: str | None
    motivo: str
    sharpe_ajuste: float | None = None
    operaciones_ajuste: int | None = None
    ancho_meseta: float | None = None
    parametros: dict | None = None
    # El gate de costes del tramo de ajuste (decisions/0143). Es la causa de
    # muerte que más se repite y la que peor se diagnostica a ojo: un Sharpe
    # alto con el coste nominal y negativo al doble no se arregla con otro
    # indicador.
    sharpe_ajuste_costes_x2: float | None = None
    ratio_coste_expectancy: float | None = None
    # El DSR del tramo de ajuste (decisions/0163).
    dsr_ajuste: float | None = None
    # El ámbito del caso, para saber qué reglas le alcanzan (decisions/0150).
    # Sale del id con `_symbol_tf`, igual que en `aprendiz.casos_desde`; vacío
    # en los diagnósticos construidos a mano, que entonces no casan con nada.
    symbol: str = ""
    timeframe: str = ""


def _bloque_memoria(diagnosticos, reglas, terreno) -> str:
    """Las reglas que alcanzan a algún caso, y el mapa (decisions/0150).

    Solo las que alcanzan: las cuarenta enteras ahogarían los seis casos, y
    una regla sobre ndx 1h no dice nada de una ruptura en oro 4h. Mismo
    criterio de ámbito que el contraste (`DesignRule.alcanza`) y misma marca
    de refutada que ve el Researcher. Devuelve "" si no hay nada que decir,
    para que el prompt sin memoria quede byte a byte el de siempre.
    """
    vistas = []
    for r in reglas or []:
        if r not in vistas and any(r.alcanza(d.symbol, d.timeframe) for d in diagnosticos):
            vistas.append(r)
    if not vistas and not terreno:
        return ""
    lineas = ["", "LO QUE EL EQUIPO YA SABE DE ESTOS ÁMBITOS"]
    if vistas:
        lineas.append("  Reglas aprendidas que alcanzan a alguno de los casos "
                      "(contexto, no prohibiciones):")
        lineas += [f"  - {'[REFUTADA POR LA PROPIA BASE APROBADA] ' if r.refuted_by_own_base else ''}"
                   f"{r.pattern}" for r in vistas]
    if terreno:
        lineas += ["", terreno,
                   "  Si la versión nueva cambia de instrumento o de timeframe, que sea "
                   "hacia donde el mapa muestra algo, no hacia lo estéril."]
    return "\n".join(lineas) + "\n"


def build_prompt(diagnosticos: list[Diagnostico], n_ideas: int,
                 reglas=None, terreno: str | None = None) -> str:
    """Idéntico para los cuatro equipos (decisions/0004).

    `reglas` y `terreno` solo llegan en el brazo `v2` (decisions/0150); sin
    ellos el prompt es el de siempre.
    """
    from team_agent.config.mercado_disponible import describe_universo

    def _num(v, fmt="{:.2f}"):
        return fmt.format(v) if v is not None else "no disponible"

    casos = []
    for i, d in enumerate(diagnosticos, 1):
        casos.append(f"""
--- CASO {i} ---
  Idea: {d.idea.name}
  Tesis: {d.idea.rationale}
  Entrada: {d.idea.entry_condition}
  Salida: {d.idea.exit_condition}
  Instrumentos: {", ".join(d.idea.instruments)}  Timeframe: {d.idea.timeframe}
  Por qué cayó: {d.motivo}

  EN EL TRAMO CON EL QUE SE AJUSTÓ:
    Sharpe: {_num(d.sharpe_ajuste)}
    Deflated Sharpe (probabilidad de que ese Sharpe no sea suerte tras los ensayos): {_num(d.dsr_ajuste)}
    Operaciones: {d.operaciones_ajuste if d.operaciones_ajuste is not None else "no disponible"}
    Ancho de meseta: {_num(d.ancho_meseta, "{:.0%}")}
    Parámetros elegidos: {d.parametros or "ninguno"}
    Sharpe al doble de costes: {_num(d.sharpe_ajuste_costes_x2)}
    Los costes se llevan: {_num(d.ratio_coste_expectancy, "{:.0%}")} del beneficio bruto por operación

  Código:
```python
{(d.codigo or "(no se conservó)")[:2500]}
```""")

    bloque_memoria = _bloque_memoria(diagnosticos, reglas, terreno)

    return f"""Estas estrategias se descartaron. Propón {n_ideas} versiones MEJORES.

{"".join(casos)}

{describe_universo()}
{bloque_memoria}
CÓMO DIAGNOSTICAR
  Los números de arriba son del tramo con el que se ajustaron los parámetros.
  No verás cómo se comportaron donde se las juzga, y es deliberado: si
  afinaras contra ese resultado, la versión nueva dejaría de poder evaluarse.

  Lo que sí puedes leer:
  - Sharpe alto en ajuste y meseta estrecha -> sobreajuste. La idea puede ser
    buena pero el código la exprime demasiado; simplifícala.
  - Sharpe bajo en ajuste -> no hay edge que rescatar. No la retoques:
    reemplázala por otra tesis sobre el mismo fenómeno, o descártala.
  - Pocas operaciones -> la condición es demasiado restrictiva, o el timeframe
    no le corresponde.
  - Cayó por el código -> la tesis puede seguir en pie; el problema era cómo
    se escribió.
  - Sharpe positivo pero negativo al doble de costes, o costes por encima de la
    mitad del beneficio por operación -> el edge es más fino que el spread:
    hace falta menos operaciones o más recorrido por operación (timeframe más largo,
    salida más lejana), no otro indicador.

QUÉ CUENTA COMO MEJORA
  Añadir un filtro con razón económica: no operar contra la tendencia dominante,
  exigir que la volatilidad esté en un régimen concreto, evitar las horas sin
  liquidez, pedir confirmación antes de entrar.

  Cambiar cómo se mide lo mismo: una medida de tendencia más robusta, una
  normalización por volatilidad, una salida que corte antes las perdedoras.

  Cambiar el instrumento o el timeframe **si hay una razón** por la que el
  fenómeno debería aparecer más claro ahí. No por probar suerte en otro sitio.

QUÉ NO CUENTA
  Retocar los valores de los parámetros. De eso ya se encarga el optimizador,
  y tu versión pasará por él igual.

  Añadir condiciones sin explicación. Cada filtro nuevo tiene que responder
  "¿por qué el mercado paga esto?". Un filtro sin razón es un parámetro más
  con el que sobreajustar.

  Amontonar indicadores. Menos partes y mejor motivadas gana.

Cada versión que propongas se evaluará **entera y desde cero**, como una idea
nueva: no hereda nada de la original. Así que propón lo que de verdad creas
mejor, no una variación menor."""


def run_mejorador(
    diagnosticos: list[Diagnostico],
    llm: LLMClient,
    n_ideas: int = 3,
    trace=lambda _: None,
    reglas=None,
    terreno: str | None = None,
):
    """Devuelve ideas nuevas a partir de las caídas. Mismo formato que el
    Researcher, así que el resto del pipeline no distingue su origen."""
    from team_agent.agents.researcher import IdeaBatch

    trace(f"mejorador: {len(diagnosticos)} casos -> {n_ideas} versiones nuevas")
    return ask_structured(
        llm, build_prompt(diagnosticos, n_ideas, reglas=reglas, terreno=terreno), IdeaBatch)


# Cuántas caídas se le enseñan. Cada caso lleva su código completo, así que
# volcarle veinte produce un prompt enorme, caro y sin foco. Con seis tiene
# material de sobra para ver patrones sin ahogarse.
MAX_CASOS = 6


def _prometedora(o) -> tuple:
    """Ordena las caídas por lo que queda de ellas que valga la pena rescatar.

    Primero las que llegaron más lejos: una que superó el optimizador tiene una
    tesis que al menos produce operaciones y una meseta, así que un filtro
    puede arreglarla. Una que ni compiló no ofrece nada que diagnosticar más
    allá del error de sintaxis.

    Dentro de cada nivel, las de más operaciones: una idea que dispara mucho
    tiene margen para que un filtro la haga selectiva; una que apenas opera no
    se arregla filtrando todavía más.
    """
    from team_agent.graph.session import (
        DROPPED_AT_CODER, DROPPED_AT_GATES, DROPPED_AT_OPTIMIZER)

    orden = {DROPPED_AT_GATES: 0, DROPPED_AT_OPTIMIZER: 1, DROPPED_AT_CODER: 2}
    return (orden.get(o.dropped_at, 3), -(o.n_trades_is or 0))


def diagnosticos_desde(outcomes, con_codigo=None, max_casos: int = MAX_CASOS
                       ) -> list[Diagnostico]:
    """Construye los diagnósticos a partir de los resultados de una sesión.

    Se saltan las que cayeron por un error no controlado: de un 429 no hay
    nada que aprender (decisions/0047).
    """
    from team_agent.graph.session import DROPPED_AT_ERROR
    from team_agent.persistence.session_io import _symbol_tf

    candidatas = sorted(
        (o for o in outcomes
         if not o.approved and o.dropped_at != DROPPED_AT_ERROR),
        key=_prometedora,
    )[:max_casos]

    salida = []
    for o in candidatas:
        symbol, timeframe = _symbol_tf(o.strategy_id)
        salida.append(Diagnostico(
            idea=o.idea,
            codigo=(con_codigo or {}).get(o.strategy_id),
            motivo=motivo_para_el_equipo(
                o.reason, etapa=o.dropped_at,
                texto_libre=getattr(o, "risk_manager_consulted", False)),
            sharpe_ajuste=o.sharpe_ajuste,
            operaciones_ajuste=o.n_trades_is or None,
            ancho_meseta=o.ancho_meseta,
            parametros=o.parametros,
            sharpe_ajuste_costes_x2=o.sharpe_ajuste_costes_x2,
            ratio_coste_expectancy=o.ratio_coste_expectancy,
            dsr_ajuste=o.dsr_ajuste,
            symbol=symbol,
            timeframe=timeframe,
        ))
    return salida
