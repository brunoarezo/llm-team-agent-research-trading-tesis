"""Rol de aprendizaje: convierte lo que falló en reglas de diseño.

QUÉ RESUELVE
    Tres sesiones seguidas sin aprobar nada, con un patrón estable: de cada
    veinte ideas, unas nueve mueren en el optimizador porque **ninguna de sus
    25 configuraciones resulta rentable en el tramo con el que se ajustan**, y
    de las que llegan a los gates casi ninguna se distingue del azar.

    La memoria del equipo guarda esos fracasos uno a uno, pero nadie los
    generaliza: `design_rules` se lee en el prompt del Researcher desde el
    principio y **no lo escribía nadie**. Este rol lo escribe.

LO QUE PUEDE VER, Y POR QUÉ ES LA DECISIÓN CENTRAL
    **Exactamente lo mismo que ya puede ver el Researcher.** Ni un dato más.

    El Researcher recibe hoy los vetos con el motivo saneado por
    `motivo_para_el_equipo` (decisions/0049) y **no ve las estrategias
    aprobadas**. Esa es la razón de que el tramo de evaluación no se filtre
    hacia la generación de ideas.

    Si este rol viera qué se aprobó, las reglas que escribiera —"las rupturas
    largas en oro funcionan"— serían un canal para meter conocimiento del
    tramo de evaluación en el prompt del Researcher, por la puerta de atrás y
    acumulándose sesión a sesión. Sería la misma fuga de decisions/0049,
    reabierta por otro sitio.

    La consecuencia se asume y es fuerte: **este rol solo puede aprender de lo
    que falla**, nunca de lo que funcionó. No escribe reglas "productivas".
    A cambio, lo que aprende es legítimo, y ahí es donde muere el 40% del
    embudo.

EL CONTRASTE NO LO ESCRIBE EL MODELO
    `n_support` y `n_contradict` los calcula el sistema contando casos, no el
    modelo afirmándolos. Una regla que habría vetado una estrategia aprobada
    se le muestra al Researcher marcada como refutada por su propia base.

    Ese contraste solo puede **debilitar** reglas: marca prohibiciones que la
    evidencia desmiente, y nunca añade una recomendación. Por eso no sirve
    para ajustar nada al tramo de evaluación, aunque se calcule contra las
    aprobadas.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field

from team_agent.agents.coder import LLMClient
from team_agent.agents.motivos import motivo_para_el_equipo
from team_agent.llm.structured import ask_structured
from team_agent.schemas.memory import DesignRule, TeamMemory

# Cuántos fracasos se le enseñan de una vez. Con el volcado entero el prompt se
# vuelve enorme y sin foco, igual que le pasaba al rol de mejora
# (decisions/0053).
MAX_CASOS = 24

# Respaldo mínimo para que una regla entre en la memoria.
#
# Con 0, la sesión 4 admitió "el seguimiento de tendencia en metales y crudo en
# 1h-4h..." acotada a xauusd 4h, sin que ninguno de los 23 fracasos observados
# cayera en ese ámbito. Una regla que no respalda ni un caso no es una
# generalización, es una conjetura — y además entra con el respaldo más bajo,
# así que ocupa sitio siendo la primera candidata al desalojo
# (decisions/0070).
RESPALDO_MINIMO = 1


@dataclass(frozen=True)
class Caso:
    """Un fracaso, contado como el Researcher tiene permitido verlo."""

    nombre: str
    tipo: str
    symbol: str
    timeframe: str
    motivo: str
    sharpe_ajuste: float | None = None
    operaciones_ajuste: int | None = None
    ancho_meseta: float | None = None
    # Del gate de costes del tramo de ajuste (decisions/0143): permite escribir
    # reglas sobre dónde el spread se come el edge, que es un mecanismo y no
    # una superstición sobre un indicador.
    sharpe_ajuste_costes_x2: float | None = None
    ratio_coste_expectancy: float | None = None
    # El DSR del tramo de ajuste (decisions/0163).
    dsr_ajuste: float | None = None


class ReglaPropuesta(BaseModel):
    """Lo que el modelo propone. El respaldo lo cuenta el sistema."""

    pattern: str = Field(max_length=300, description="la regla, en una frase")
    symbol: str | None = Field(default=None, description="instrumento al que aplica, o null")
    timeframe: str | None = Field(default=None, description="timeframe al que aplica, o null")
    kind: str = Field(default="sterile", description="sterile | design | open_frontier")


class ReglaBatch(BaseModel):
    reglas: list[ReglaPropuesta] = Field(description="reglas de diseño")


def build_prompt(casos: list[Caso], vigentes: list[DesignRule], n_reglas: int,
                 terreno: str | None = None,
                 candidatas: list[dict] | None = None) -> str:
    """Idéntico para los cuatro equipos (decisions/0004).

    `terreno` es el mismo mapa que ve el Researcher en los brazos que lo ven
    (decisions/0148): ni un dato más que quien propone (0056). Sirve para
    acotar el ámbito de una regla, no para escribir reglas en positivo: una
    celda con aprobadas no admite una regla que la prohíba entera, y el
    contraste la marcaría como refutada.
    """
    def _num(v, fmt="{:.2f}"):
        return fmt.format(v) if v is not None else "no disponible"

    bloque = "\n".join(
        f"  - {c.nombre[:70]} [{c.tipo}] en {c.symbol} {c.timeframe}\n"
        f"      cayó por: {c.motivo}\n"
        f"      en el tramo de ajuste: Sharpe {_num(c.sharpe_ajuste)} "
        f"(deflated {_num(c.dsr_ajuste)}), "
        f"{c.operaciones_ajuste if c.operaciones_ajuste is not None else '?'} operaciones, "
        f"meseta {_num(c.ancho_meseta, '{:.0%}')}\n"
        f"      al doble de costes: Sharpe {_num(c.sharpe_ajuste_costes_x2)}; "
        f"los costes se llevan {_num(c.ratio_coste_expectancy, '{:.0%}')} "
        f"del beneficio bruto por operación"
        for c in casos
    )

    ya = ""
    if vigentes:
        ya = "\nREGLAS QUE YA EXISTEN (no las repitas; puedes afinar o contradecir)\n" + "\n".join(
            f"  - {r.pattern}" + (" [ya refutada por la propia base]" if r.refuted_by_own_base else "")
            for r in vigentes
        ) + "\n"

    contexto = ""
    if terreno:
        contexto = (
            f"\n{terreno}\n"
            "Usa el mapa para acotar el ámbito de cada regla: si una celda tiene\n"
            "aprobadas, una regla que la prohíba entera se marcará como refutada.\n"
            "Sigue escribiendo solo sobre lo que falló.\n")

    # Hipótesis de regla del Forense de la mesa (Parte C). Son contexto, no
    # reglas: lo que entre en la memoria lo decide lo que el modelo devuelva y
    # los filtros de siempre (ámbito, RESPALDO_MINIMO). Sin candidatas el
    # prompt queda byte a byte el de siempre.
    if candidatas:
        def _ambito(c):
            s = c.get("scope") or {}
            return " ".join(v for v in (s.get("symbol"), s.get("timeframe")) if v) or "sin ámbito"

        contexto += (
            "\nHIPÓTESIS DE REGLA PROPUESTAS POR EL FORENSE (no son reglas; contrastalas "
            "con los casos)\n"
            + "\n".join(f"  - {str(c.get('pattern', ''))[:300]} [{_ambito(c)}]"
                        for c in candidatas)
            + "\n")

    return f"""Estos intentos fallaron. Escribe {n_reglas} reglas de diseño que le
ahorren a quien propone ideas volver a caer en lo mismo.

LO QUE FALLÓ
{bloque}
{ya}{contexto}
QUÉ ES UNA REGLA ÚTIL
  Concreta y comprobable: dice qué construcción, sobre qué instrumento o qué
  timeframe, no funciona, y **por qué mecanismo**. "La reversión a la media en
  horizontes de 4h sobre pares de divisas del G10 no produce suficientes
  operaciones rentables porque el rango diario no cubre el spread" sirve.
  "Evitar el momentum" no sirve.

  Fíjate en lo que se repite. Un fracaso aislado puede ser mala suerte o mal
  código; tres del mismo tipo sobre el mismo horizonte son una regularidad.

  Cada regla tiene que fijar `symbol` o `timeframe` —al menos uno—. Una regla
  sin ámbito prohíbe una familia entera, y eso seca el espacio de búsqueda:
  ningún equipo puede permitirse dejar de mirar donde no ha mirado bien.

  **Si en el texto nombras instrumentos, pon uno de ellos en `symbol`.** Una
  regla que habla de usdjpy y gbpusd pero se declara solo como "1h" queda
  aplicándose a los diecinueve instrumentos a esa frecuencia, que no es lo que
  dices ni lo que has observado.

  Escribe cada regla sobre casos que estén en la lista de arriba. Una regla que
  no describa ninguno de los fracasos que acabas de ver se descarta.

QUÉ NO ESCRIBIR
  Reglas sobre lo que **sí** funciona. No estás viendo estrategias que hayan
  prosperado, así que cualquier afirmación en positivo sería inventada.

  Consejos genéricos de gestión de riesgo. Aquí solo interesa qué
  construcciones no producen ventaja, y en qué parte del mercado.

  Reglas que repitan una ya existente con otras palabras.

CÓMO SE VAN A USAR
  Se le muestran a quien genera ideas como contexto, no como prohibiciones.
  Además se contrastan contra las estrategias que el equipo tenga aprobadas: si
  una regla habría vetado alguna de ellas, se mostrará marcada como refutada
  por la propia evidencia del equipo. Escribe reglas que resistan ese
  contraste: cuanto más precisa sea el ámbito, menos riesgo de que la regla se
  esté comiendo algo que sí funciona."""


def _simbolos_nombrados(texto: str) -> set[str]:
    """Instrumentos del universo que el texto de la regla menciona."""
    from team_agent.config.universe import BY_SYMBOL

    bajo = texto.lower()
    return {s for s in BY_SYMBOL if s in bajo}


def _ambito_coherente(regla: DesignRule) -> bool:
    """Que el ámbito no sea mucho más ancho que lo que la regla dice.

    Una regla que en su texto nombra usdjpy y gbpusd pero se declara solo como
    "1h" queda aplicándose a los diecinueve instrumentos a esa frecuencia. El
    ámbito es lo que cuenta el respaldo, así que ese desajuste lo infla y
    distorsiona qué regla se desaloja al llenarse la memoria
    (decisions/0070).
    """
    nombrados = _simbolos_nombrados(regla.pattern)
    if not nombrados:
        return True  # habla de un timeframe en general: es legítimo
    declarado = regla.scope.get("symbol", "")
    # Un par se declara como "xauusd-xagusd": basta con que una pata coincida.
    return any(s in declarado for s in nombrados)


def contrastar(
    reglas: list[DesignRule], memoria: TeamMemory, casos: list[Caso]
) -> list[DesignRule]:
    """Cuenta el respaldo y la refutación de cada regla. No lo hace el modelo.

    `n_support`: cuántos de los fracasos observados caen dentro del ámbito de
    la regla. Es lo que la sostiene, y lo que decide qué regla se desaloja
    cuando la memoria se llena.

    `n_contradict`: cuántas estrategias **aprobadas** habría vetado. Si es
    mayor que cero, la regla se le presenta al Researcher marcada como
    refutada por su propia base.
    """
    aprobadas = memoria.active_strategies + memoria.dormant_strategies
    salida = []
    for r in reglas:
        salida.append(r.model_copy(update={
            "n_support": sum(1 for c in casos if r.alcanza(c.symbol, c.timeframe)),
            "n_contradict": sum(1 for a in aprobadas if r.alcanza(a.symbol, a.timeframe)),
        }))
    return salida


def casos_desde(outcomes, max_casos: int = MAX_CASOS) -> list[Caso]:
    """Los fracasos de una sesión, saneados como el Researcher los ve.

    Se saltan las que cayeron por un error no controlado: de un 429 no hay nada
    que aprender (decisions/0047).
    """
    from team_agent.graph.session import DROPPED_AT_ERROR
    from team_agent.persistence.session_io import _symbol_tf

    salida = []
    for o in outcomes:
        if o.approved or o.dropped_at == DROPPED_AT_ERROR:
            continue
        symbol, timeframe = _symbol_tf(o.strategy_id)
        salida.append(Caso(
            nombre=o.idea.name, tipo=o.idea.type, symbol=symbol, timeframe=timeframe,
            motivo=motivo_para_el_equipo(
                o.reason, etapa=o.dropped_at,
                texto_libre=getattr(o, "risk_manager_consulted", False)),
            sharpe_ajuste=o.sharpe_ajuste,
            operaciones_ajuste=o.n_trades_is or None,
            ancho_meseta=o.ancho_meseta,
            sharpe_ajuste_costes_x2=o.sharpe_ajuste_costes_x2,
            ratio_coste_expectancy=o.ratio_coste_expectancy,
            dsr_ajuste=o.dsr_ajuste,
        ))
    return salida[:max_casos]


def run_aprendiz(
    casos: list[Caso],
    memoria: TeamMemory,
    llm: LLMClient,
    session_number: int,
    n_reglas: int = 3,
    trace=lambda _: None,
    terreno: str | None = None,
    candidatas: list[dict] | None = None,
) -> list[DesignRule]:
    """Propone reglas, las contrasta y devuelve las que sobreviven al formato.

    Las reglas sin ámbito concreto se descartan aquí: el esquema las rechaza y
    una regla mal formada no debe tumbar la sesión entera.
    """
    if not casos:
        return []

    trace(f"aprendiz: {len(casos)} fracasos -> pide {n_reglas} reglas")
    r = ask_structured(llm, build_prompt(casos, memoria.design_rules, n_reglas, terreno=terreno,
                                         candidatas=candidatas), ReglaBatch)
    if not r.ok or not r.value.reglas:
        trace("aprendiz: no devolvio reglas utilizables")
        return []

    reglas = []
    for p in r.value.reglas:
        scope = {k: v for k, v in (("symbol", p.symbol), ("timeframe", p.timeframe)) if v}
        kind = p.kind if p.kind in ("sterile", "design", "open_frontier") else "sterile"
        try:
            regla = DesignRule(
                kind=kind, pattern=p.pattern, scope=scope, session_added=session_number)
        except ValueError:
            trace(f"aprendiz: sin ambito, descartada: {p.pattern[:60]}")
            continue
        if not _ambito_coherente(regla):
            trace(f"aprendiz: nombra instrumentos que no declara, descartada: "
                  f"{p.pattern[:60]}")
            continue
        reglas.append(regla)

    # El respaldo solo se conoce después de contrastar, así que el filtro por
    # evidencia va aquí y no en el bucle de arriba.
    salida = []
    for regla in contrastar(reglas, memoria, casos):
        if regla.n_support < RESPALDO_MINIMO:
            trace(f"aprendiz: ningun fracaso la respalda, descartada: "
                  f"{regla.pattern[:60]}")
            continue
        salida.append(regla)
    return salida
