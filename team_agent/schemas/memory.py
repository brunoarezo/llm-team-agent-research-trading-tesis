"""Team Memory y Strategy Universe (activa / dormante / vetada).

Base: bibliografía/diagrama-y-especificaciones-team-agent.md §5, con el diseño
en dos niveles y la cota dura de decisions/0007.

POR QUÉ LA MEMORIA NORMATIVA TIENE UN LÍMITE QUE PYDANTIC IMPONE
    El repo preview fijó por convención un tope de ~200 líneas para su memoria
    normativa y documentó honestamente que la disciplina se cumplió y el
    archivo creció igual: hoy tiene 2.717. Una fábrica que funciona genera
    conocimiento más rápido de lo que se puede comprimir.

    La conclusión no es "más disciplina" sino que el límite debe ser
    estructural. Aquí lo impone el propio modelo: `design_rules` no puede
    exceder `DESIGN_RULES_MAX`, y al llenarse se desaloja la regla con menos
    respaldo.

POR QUÉ CADA REGLA LLEVA n_contradict
    El preview descubrió que una regla escrita desde la narrativa de un solo
    fallo puede codificar una causa inexistente, y luego se aplica sin
    fricción. Su remedio era una instrucción: contrastar contra la base
    aprobada antes de ascender un diagnóstico a regla. Aquí es mecánico —
    `n_contradict` cuenta las estrategias aprobadas que la regla habría vetado,
    y si es mayor que cero la regla se presenta marcada como refutada por la
    propia base del equipo.
"""

from collections.abc import Callable
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from team_agent.config.settings import DESIGN_RULES_MAX, REGLAS_RECIENTES


class ApprovedStrategy(BaseModel):
    id: str
    name: str
    source: str  # URL o "self-generated"
    type: str
    # Firma de la idea que la originó. Se guarda al aprobar porque no se puede
    # reconstruir después: la estrategia no conserva sus condiciones de entrada
    # y salida en texto, y sin ella el deduplicado contra lo ya aprobado no
    # tendría contra qué comparar.
    idea_signature: str
    symbol: str
    timeframe: str
    code: str
    best_params: dict
    insample_sharpe: float
    outsample_sharpe: float
    sharpe_ratio: float  # = outsample_sharpe
    sortino_ratio: float
    max_drawdown: float
    n_trades_is: int
    n_trades_oos: int
    approved_date: date
    regime_at_approval: str | None = None
    regime_performance: dict = Field(default_factory=dict)

    status: Literal["ACTIVE", "DORMANT"]
    weight: float | None = None  # peso HRP actual (solo si ACTIVE)
    rolling_sharpe_30d: float | None = None


class VetoRecord(BaseModel):
    """Veto de scope acotado.

    `scope` fija la combinación concreta rechazada — activo, timeframe,
    dirección — y nunca una familia entera. Vetar por familia es lo que secó el
    espacio de búsqueda del repo preview (decisions/0007).
    """

    id: str
    strategy_name: str
    strategy_type: str
    idea_signature: str | None = None
    scope: dict
    veto_reason: str
    veto_date: date
    challenger_verdict: str | None = None
    auto_veto_triggered: bool = False
    session_number: int


class DesignRule(BaseModel):
    """Regla de la memoria normativa, con su propio contraste incorporado."""

    kind: Literal["sterile", "productive", "design", "open_frontier"]
    pattern: str = Field(max_length=300)
    # La combinación concreta de la que habla la regla, con las mismas claves
    # que `VetoRecord.scope`. Sin ella el contraste no se puede calcular y la
    # regla sería una prohibición de familia entera, que es justo lo que secó
    # el espacio de búsqueda del repo preview (decisions/0007, 0056).
    scope: dict = Field(default_factory=dict)
    n_support: int = 0  # caídas del tramo de ajuste que la respaldan
    n_contradict: int = 0  # aprobadas que la regla habría vetado
    session_added: int

    @field_validator("scope")
    @classmethod
    def _acotada(cls, v: dict) -> dict:
        """Una regla sin ámbito hablaría de todo, y no se podría refutar."""
        if not any(k in v and v[k] for k in ("symbol", "timeframe")):
            raise ValueError(
                "scope debe fijar al menos 'symbol' o 'timeframe': una regla sin "
                "ámbito concreto no se puede contrastar contra la base aprobada")
        return v

    @property
    def refuted_by_own_base(self) -> bool:
        return self.n_contradict > 0

    @property
    def evidencia_neta(self) -> int:
        """Respaldo menos refutación: lo que decide si la regla se queda.

        Puntuar solo por `n_support` deja sobrevivir a una regla que las
        propias aprobadas del equipo desmienten, por encima de una correcta con
        menos respaldo bruto (decisions/0077). Restar la evidencia en contra es
        la adaptación del ciclo de vida de ExpeL —donde el contador de
        importancia baja con cada DOWNVOTE y a cero la intuición se elimina— con
        una diferencia a nuestro favor: allí los votos los emite el modelo, y
        aquí los dos contadores se calculan contra la base aprobada, así que el
        desalojo sigue siendo determinista e idéntico entre equipos.
        """
        return self.n_support - self.n_contradict

    def alcanza(self, symbol: str, timeframe: str) -> bool:
        """Si la regla habla de esta combinación.

        Compara **solo** por instrumento y timeframe, que son canónicos. El
        tipo de estrategia lo escribe el modelo en prosa libre —"mean
        reversion", "reversión a la media condicionada por régimen"— y casarlo
        por texto no dispararía casi nunca, dejando un contraste que parece
        funcionar y nunca salta.

        La consecuencia asumida es que el contraste sobra-refuta: una regla
        sobre reversión en oro 4h queda marcada por una ruptura aprobada en oro
        4h. Se prefiere ese error, porque lo que este mecanismo existe para
        impedir es el dogma, y sobre-refutar debilita reglas en vez de
        endurecerlas.
        """
        s, t = self.scope.get("symbol"), self.scope.get("timeframe")
        return (not s or s == symbol) and (not t or t == timeframe)


class PortfolioState(BaseModel):
    active_strategies: list[ApprovedStrategy] = Field(default_factory=list)
    weights: dict = Field(default_factory=dict)
    portfolio_sharpe: float | None = None
    portfolio_max_dd: float | None = None
    last_rebalance: date | None = None
    n_active: int = 0


class TeamMemory(BaseModel):
    """Memoria de un equipo. Arranca vacía en los cuatro (decisions/0004)."""

    team_name: str

    # Strategy Universe
    active_strategies: list[ApprovedStrategy] = Field(default_factory=list)
    dormant_strategies: list[ApprovedStrategy] = Field(default_factory=list)
    vetoed_strategies: list[VetoRecord] = Field(default_factory=list)

    # Memoria normativa, acotada por construcción.
    design_rules: list[DesignRule] = Field(default_factory=list, max_length=DESIGN_RULES_MAX)

    active_portfolio: PortfolioState = Field(default_factory=PortfolioState)
    pre_filter_dataset: list[dict] = Field(default_factory=list)

    total_sessions: int = 0
    total_ideas_generated: int = 0
    total_approved: int = 0
    total_vetoed: int = 0
    # Variable medida, no filtro: la tasa de autocensura es un resultado de la
    # tesis y se compara entre equipos (decisions/0007).
    total_ideas_similar_to_vetoed: int = 0

    @property
    def approval_rate(self) -> float:
        return self.total_approved / self.total_ideas_generated if self.total_ideas_generated else 0.0

    @property
    def self_censorship_rate(self) -> float:
        if not self.total_ideas_generated:
            return 0.0
        return self.total_ideas_similar_to_vetoed / self.total_ideas_generated

    def add_design_rule(
        self,
        rule: DesignRule,
        cobertura: Callable[[DesignRule], int] | None = None,
    ) -> DesignRule | None:
        """Añade una regla; si la memoria está llena, desaloja una.

        SIN `cobertura` — el criterio de decisions/0077, intacto
            Gana la evidencia NETA (`n_support - n_contradict`). Una regla que
            las propias aprobadas desmienten sale antes que una correcta con
            menos respaldo bruto, y si la nueva es la más débil de todas, no
            entra. Es lo que corren `completa`, `solo_vetos` y la cola de 233
            sesiones del control, así que no se toca ni un byte.

        CON `cobertura` — el criterio de decisions/0149
            El anterior congeló la memoria: 37 de 40 reglas son de sesiones
            <= 74, con 625 descartes por "memoria llena" contra 45 admisiones.
            La causa es estructural: `n_support` se cuenta una sola vez, contra
            los fracasos de la sesión que vio nacer la regla, así que una regla
            de la sesión 230 compite con un respaldo que nunca va a crecer
            contra reglas viejas que acumularon el suyo cuando la memoria aún
            tenía sitio. El resultado es una memoria que no puede aprender
            nada nuevo.

            El criterio nuevo tiene tres piezas:

            1. **La regla nueva SIEMPRE entra.** Lo que se mide es si el equipo
               aprende; una memoria que rechaza lo aprendido no puede mostrarlo.
            2. **Cupo protegido**: las `REGLAS_RECIENTES` últimas no se
               desalojan. Sin él, una regla nace y muere en la misma sesión sin
               llegar a acumular cobertura. La primera de ese cupo "se gradúa"
               en cada llamada y vuelve a ser elegible.
            3. **Orden de salida**: primero la DORMIDA (`cobertura(r) == 0`:
               su ámbito lleva la ventana entera sin un solo envío, así que no
               puede estar guiando nada), después la de menor evidencia neta, y
               a igualdad la más antigua.

            `cobertura` la construye quien llama, desde
            `terreno.cobertura_por_ambito`, para que este módulo no dependa de
            la base.

        Devuelve la regla desalojada, o `None` si había sitio. Sin `cobertura`
        puede devolver la propia `rule` si no entró; con `cobertura`, nunca.
        """
        if len(self.design_rules) < DESIGN_RULES_MAX:
            self.design_rules.append(rule)
            return None

        if cobertura is None:
            peor = min(self.design_rules, key=lambda r: r.evidencia_neta)
            if rule.evidencia_neta <= peor.evidencia_neta:
                return rule  # la nueva es la más débil: no entra
            self.design_rules.remove(peor)
            self.design_rules.append(rule)
            return peor

        # `design_rules` está en orden de llegada, así que las últimas son las
        # recientes. La primera del cupo es la que se gradúa y vuelve a competir.
        recientes = self.design_rules[-REGLAS_RECIENTES:]
        candidatas = self.design_rules[:-REGLAS_RECIENTES] + recientes[:1]
        peor = min(candidatas,
                   key=lambda r: (cobertura(r) > 0, r.evidencia_neta, r.session_added))
        self.design_rules.remove(peor)
        self.design_rules.append(rule)
        return peor

    def recontrastar(self) -> None:
        """Recalcula `n_contradict` de todas las reglas contra la base de HOY.

        `n_contradict` se fija al nacer (`aprendiz.contrastar`) y no se
        refresca nunca, así que una regla de la sesión 30 sigue diciendo que
        ninguna aprobada la desmiente aunque el equipo lleve doscientas
        aprobando justo en su ámbito. Eso rompe las dos cosas que el contador
        sostiene: la marca [REFUTADA POR LA PROPIA BASE APROBADA] que ve quien
        propone, y el orden de desalojo, que se calcula sobre la evidencia neta
        (decisions/0007, 0149).

        Misma fórmula que `aprendiz.contrastar`: solo instrumento y timeframe,
        que son canónicos. `n_support` no se toca — se cuenta contra los
        fracasos que la regla describió, y esos no cambian.
        """
        aprobadas = self.active_strategies + self.dormant_strategies
        for i, r in enumerate(self.design_rules):
            self.design_rules[i] = r.model_copy(update={
                "n_contradict": sum(1 for a in aprobadas
                                    if r.alcanza(a.symbol, a.timeframe)),
            })

