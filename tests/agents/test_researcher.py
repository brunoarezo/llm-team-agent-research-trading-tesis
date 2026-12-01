"""Tests del Researcher.

Lo que hay que verificar es que **no filtre** por los vetos acumulados —el
cambio de especificación de decisions/0007— y que las cuotas y el deduplicado
sean deterministas, porque de eso depende que la comparación entre equipos mida
el modelo y no el andamiaje.
"""

import json
from datetime import date

import pytest

from team_agent.agents.researcher import (
    SOURCE_QUOTA_TOLERANCE,
    ResearcherResult,
    build_prompt,
    is_self_generated,
    resembles_vetoed,
    run_researcher,
    signature,
)
from team_agent.data.sources import WEB_IDEA_RATIO
from team_agent.schemas.memory import TeamMemory, VetoRecord
from team_agent.schemas.orchestrator import OrchestratorOutput
from team_agent.schemas.strategy import StrategyIdea


def idea(name="Idea", tipo="momentum", entry="RSI < 30", exit_="RSI > 50",
         tf="1h", source="quantpedia.com", instrumentos=None):
    return StrategyIdea(
        name=name, source=source, type=tipo, rationale="r", entry_condition=entry,
        exit_condition=exit_, instruments=instrumentos or ["xauusd"],
        timeframe=tf, risk_profile="moderate",
        regime_fit=["bull"], param_hints={},
    )


def lote(*ideas: StrategyIdea) -> str:
    return json.dumps({"ideas": [json.loads(i.model_dump_json()) for i in ideas]})


class LLMFalso:
    def __init__(self, *respuestas: str):
        self.respuestas = list(respuestas)
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.respuestas[min(len(self.prompts) - 1, len(self.respuestas) - 1)]


@pytest.fixture
def orquestador():
    return OrchestratorOutput(
        mode="exploration", context_brief="El portfolio está vacío.",
        focus_hint="reversión y ruptura",
    )


@pytest.fixture
def memoria_con_veto():
    return TeamMemory(
        team_name="kimi",
        vetoed_strategies=[
            VetoRecord(
                id="v1", strategy_name="Cruce de medias", strategy_type="momentum",
                scope={"symbol": "xauusd", "timeframe": "1h"},
                veto_reason="óptimo aislado, sin meseta",
                veto_date=date(2026, 3, 1), session_number=1,
            )
        ],
    )


class TestNoFiltraPorVetos:
    """decisions/0007: el auto-veto semántico es un confound dependiente del
    modelo, así que los vetos son contexto y nunca filtro."""

    def test_una_idea_del_tipo_vetado_no_se_descarta(self, orquestador, memoria_con_veto):
        r = run_researcher(
            orquestador, memoria_con_veto, LLMFalso(lote(idea(tipo="momentum"))),
            before_date="2018-01-01", n_ideas=1,
        )
        assert len(r.ideas) == 1
        assert r.ideas[0].type == "momentum"

    def test_pero_se_cuenta_como_parecida_a_vetada(self, orquestador, memoria_con_veto):
        r = run_researcher(
            orquestador, memoria_con_veto, LLMFalso(lote(idea(tipo="momentum"))),
            before_date="2018-01-01", n_ideas=1,
        )
        assert r.similar_to_vetoed == 1

    def test_el_prompt_los_presenta_como_contexto_no_prohibicion(
        self, orquestador, memoria_con_veto
    ):
        prompt = build_prompt(orquestador, memoria_con_veto, "2018-01-01", 5)
        assert "NO prohibiciones" in prompt
        assert "No descartes una familia entera" in prompt

    def test_sin_vetos_no_aparece_el_bloque(self, orquestador):
        prompt = build_prompt(orquestador, TeamMemory(team_name="kimi"), "2018-01-01", 5)
        assert "YA RECHAZADAS" not in prompt


class TestDeduplicado:
    def test_misma_logica_y_distinto_nombre_es_la_misma_idea(self):
        a = idea(name="RSI bajo", entry="RSI < 30", exit_="RSI > 50")
        b = idea(name="Sobreventa", entry="rsi  <  30 ", exit_="RSI>50")
        assert signature(a) == signature(b)

    def test_umbral_distinto_es_otra_idea(self):
        a = idea(entry="RSI < 30")
        b = idea(entry="RSI < 20")
        assert signature(a) != signature(b)

    def test_timeframe_distinto_es_otra_idea(self):
        assert signature(idea(tf="1h")) != signature(idea(tf="4h"))

    def test_descarta_las_ya_evaluadas_por_el_equipo(self, orquestador):
        repetida = idea()
        r = run_researcher(
            orquestador, TeamMemory(team_name="kimi"), LLMFalso(lote(repetida)),
            before_date="2018-01-01", n_ideas=1,
            evaluated_signatures={signature(repetida)},
        )
        assert r.ideas == []
        assert r.duplicates_dropped > 0

    def test_descarta_duplicados_dentro_del_mismo_lote(self, orquestador):
        """Dos ideas con la misma lógica y distinto nombre son una sola."""
        r = run_researcher(
            orquestador, TeamMemory(team_name="kimi"),
            LLMFalso(lote(idea(name="A"), idea(name="B distinto nombre"))),
            before_date="2018-01-01", n_ideas=2,
        )
        assert len(r.ideas) == 1
        assert r.duplicates_dropped > 0


class TestCotaDeLlamadas:
    """Sin cota, un modelo que devuelve siempre lo mismo dejaría el bucle
    girando para siempre: las ideas se descartan por duplicadas, el contador no
    avanza y la respuesta nunca está vacía. Colgaría la sesión sin dar señal."""

    def test_termina_aunque_el_modelo_repita_siempre(self, orquestador):
        repetida = idea()
        llm = LLMFalso(lote(repetida))
        r = run_researcher(
            orquestador, TeamMemory(team_name="kimi"), llm,
            before_date="2018-01-01", n_ideas=10, batch_size=5,
            evaluated_signatures={signature(repetida)},
        )
        assert r.ideas == []
        assert len(llm.prompts) <= 5, "no debe insistir indefinidamente"

    def test_no_gasta_llamadas_de_mas_si_las_consigue_a_la_primera(self, orquestador):
        llm = LLMFalso(lote(idea(name="A", entry="RSI<30"), idea(name="B", entry="RSI<20")))
        run_researcher(orquestador, TeamMemory(team_name="kimi"), llm,
                       before_date="2018-01-01", n_ideas=2, batch_size=2)
        assert len(llm.prompts) == 1


class TestCuotaDeFuentes:
    """Se mide, no se impone: sin comprobarlo, "70% web" sería lo que el modelo
    hubiera sentido."""

    @pytest.mark.parametrize(
        "fuente,propia",
        [("self-generated", True), ("Self Generated", True), ("propia", True),
         ("", True), ("quantpedia.com/strategies", False), ("arxiv.org/abs/1234", False)],
    )
    def test_clasifica_el_origen(self, fuente, propia):
        assert is_self_generated(idea(source=fuente)) is propia

    def test_calcula_la_proporcion_web(self):
        r = ResearcherResult(ideas=[
            idea(source="web1"), idea(source="web2"),
            idea(source="web3"), idea(source="self-generated"),
        ])
        assert r.web_ratio == pytest.approx(0.75)
        assert r.n_self_generated == 1

    def test_detecta_una_mezcla_que_ignora_la_instruccion(self):
        todas_propias = ResearcherResult(ideas=[idea(source="self-generated")] * 4)
        assert todas_propias.web_ratio == 0.0
        assert not todas_propias.meets_source_quota

    def test_acepta_una_mezcla_dentro_de_la_tolerancia(self):
        r = ResearcherResult(ideas=[idea(source=f"web{i}") for i in range(7)]
                             + [idea(source="self-generated")] * 3)
        assert abs(r.web_ratio - WEB_IDEA_RATIO) <= SOURCE_QUOTA_TOLERANCE
        assert r.meets_source_quota

    def test_sin_ideas_no_divide_por_cero(self):
        assert ResearcherResult().web_ratio == 0.0


class TestLotes:
    def test_pide_varios_lotes_hasta_completar(self, orquestador):
        llm = LLMFalso(
            lote(idea(name="A", entry="RSI < 30")),
            lote(idea(name="B", entry="RSI < 25")),
            lote(idea(name="C", entry="RSI < 20")),
        )
        r = run_researcher(orquestador, TeamMemory(team_name="kimi"), llm,
                           before_date="2018-01-01", n_ideas=3, batch_size=1)
        assert len(r.ideas) == 3
        assert len(llm.prompts) == 3

    def test_le_dice_al_modelo_lo_que_ya_propuso(self, orquestador):
        llm = LLMFalso(
            lote(idea(name="Primera", entry="RSI < 30")),
            lote(idea(name="Segunda", entry="RSI < 20")),
        )
        run_researcher(orquestador, TeamMemory(team_name="kimi"), llm,
                       before_date="2018-01-01", n_ideas=2, batch_size=1)
        assert "YA PROPUESTAS" in llm.prompts[1]
        assert "Primera" in llm.prompts[1]

    def test_un_lote_fallido_no_anula_la_sesion(self, orquestador):
        """Se devuelve lo conseguido en lugar de perderlo todo."""
        llm = LLMFalso(lote(idea(name="A")), "no es json")
        r = run_researcher(orquestador, TeamMemory(team_name="kimi"), llm,
                           before_date="2018-01-01", n_ideas=4, batch_size=1)
        assert len(r.ideas) == 1
        assert r.format_failures > 0

    def test_no_devuelve_mas_de_las_pedidas(self, orquestador):
        llm = LLMFalso(lote(idea(name="A", entry="RSI<30"), idea(name="B", entry="RSI<20"),
                            idea(name="C", entry="RSI<10")))
        r = run_researcher(orquestador, TeamMemory(team_name="kimi"), llm,
                           before_date="2018-01-01", n_ideas=2, batch_size=3)
        assert len(r.ideas) == 2


class TestAntiLookahead:
    def test_el_prompt_declara_la_fecha_limite(self, orquestador):
        prompt = build_prompt(orquestador, TeamMemory(team_name="kimi"), "2018-01-01", 5)
        assert "2018-01-01" in prompt
        assert "no uses información posterior" in prompt.lower()


class TestReglasDeDiseno:
    def test_marca_las_refutadas_por_la_propia_base(self, orquestador):
        from team_agent.schemas.memory import DesignRule

        memoria = TeamMemory(team_name="kimi", design_rules=[
            DesignRule(kind="sterile", pattern="momentum falla en metales",
                       n_support=2, n_contradict=3, session_added=1),
        ])
        prompt = build_prompt(orquestador, memoria, "2018-01-01", 5)
        assert "[REFUTADA POR LA PROPIA BASE APROBADA]" in prompt


class TestElCorteEsAnteriorAlTramoDeEvaluacion:
    """El riesgo no es que una idea sea reciente: es que se supiera que
    funcionaba mirando los datos con los que después la vamos a juzgar.

    Basta con que el corte sea anterior al tramo de evaluación. Una idea
    conocida en 2021 pudo seleccionarse mirando 2018-2021 —el tramo de
    ajuste— y sigue siendo una prueba honesta sobre 2022-2026
    (decisions/0065).
    """

    def test_el_corte_precede_al_tramo_de_evaluacion_mas_temprano(self):
        from team_agent.data.sources import IDEAS_ANTERIORES_A

        assert IDEAS_ANTERIORES_A < "2022-03-30", (
            "el tramo de evaluación más temprano de los 35 instrumentos empieza "
            "el 2022-03-30: un corte posterior dejaría entrar ideas elegidas "
            "sabiendo cómo se comportó ese tramo")

    def test_el_corte_no_es_el_inicio_del_periodo(self):
        """Atarlo a 2018 excluía cuatro años de literatura sin necesidad."""
        from team_agent.config.universe import EXPERIMENT_START
        from team_agent.data.sources import IDEAS_ANTERIORES_A

        assert IDEAS_ANTERIORES_A > EXPERIMENT_START

    def test_la_fecha_llega_al_prompt(self):
        from team_agent.data.sources import IDEAS_ANTERIORES_A
        from team_agent.graph import session as ses

        fuente = (ses.__file__)
        with open(fuente, encoding="utf-8") as f:
            texto = f.read()
        assert "before_date=IDEAS_ANTERIORES_A" in texto, (
            "si la sesión pasa otra fecha, la constante no sirve de nada")
        assert IDEAS_ANTERIORES_A


class TestLosHintsSonLaGrillaQueSeOptimiza:
    def test_el_prompt_explica_para_que_sirven_los_param_hints(self):
        from team_agent.agents.researcher import build_prompt
        from team_agent.schemas.memory import TeamMemory
        from team_agent.schemas.orchestrator import OrchestratorOutput

        brief = OrchestratorOutput(
            mode="exploration", context_brief="x", focus_hint="y",
            target_asset_classes=[], avoid=[], session_number=2, n_ideas_target=5)
        prompt = build_prompt(brief, TeamMemory(team_name="t"), "2018-01-01", 5)

        assert "param_hints" in prompt
        # H5: el prompt escribe "MISMO nombre" en mayúsculas.
        assert "mismo nombre" in prompt.lower()


class TestElTerrenoEntraEnElPrompt:
    """decisions/0148: el mapa va tras las reglas y antes de los vetos, y solo en
    los brazos que lo ven."""

    MAPA = "MAPA DEL TERRENO (recuentos, hasta la sesión 9; no son órdenes)\n    tendencia    4h 112→34"

    def _memoria(self):
        from team_agent.schemas.memory import DesignRule

        m = TeamMemory(team_name="kimi")
        m.design_rules = [DesignRule(kind="sterile", pattern="LA-REGLA",
                                     scope={"timeframe": "4h"}, session_added=1)]
        m.vetoed_strategies = [VetoRecord(
            id="v1", strategy_name="EL-VETO", strategy_type="momentum",
            scope={"symbol": "xauusd", "timeframe": "1h"},
            veto_reason="óptimo aislado, sin meseta",
            veto_date=date(2026, 3, 1), session_number=1)]
        return m

    def test_v2_lo_pone_entre_las_reglas_y_los_vetos(self, orquestador):
        p = build_prompt(orquestador, self._memoria(), "2022-01-01", n_ideas=3,
                         modo_memoria="v2", terreno=self.MAPA)
        assert p.index("LA-REGLA") < p.index("MAPA DEL TERRENO") < p.index("EL-VETO")

    def test_por_defecto_no_aparece(self, orquestador):
        """`completa` es la cola de comparación: no puede moverse ni un byte."""
        con = build_prompt(orquestador, self._memoria(), "2022-01-01", n_ideas=3,
                           terreno=self.MAPA)
        sin = build_prompt(orquestador, self._memoria(), "2022-01-01", n_ideas=3)
        assert con == sin
        assert "MAPA DEL TERRENO" not in con

    def test_un_terreno_vacio_no_deja_hueco(self, orquestador):
        """Sesión 1 de un brazo v2: el mapa está vacío y `describir_terreno`
        devuelve "". El prompt tiene que ser el mismo que sin terreno."""
        vacio = build_prompt(orquestador, self._memoria(), "2022-01-01", n_ideas=3,
                             modo_memoria="v2", terreno="")
        nada = build_prompt(orquestador, self._memoria(), "2022-01-01", n_ideas=3,
                            modo_memoria="v2", terreno=None)
        assert vacio == nada

    def test_run_researcher_lo_reenvia_en_cada_lote(self, orquestador):
        llm = LLMFalso(lote(idea("A", entry="a")), lote(idea("B", entry="b")))
        run_researcher(orquestador, self._memoria(), llm, "2022-01-01", n_ideas=2,
                       batch_size=1, modo_memoria="v2", terreno=self.MAPA)
        assert len(llm.prompts) == 2
        assert all("MAPA DEL TERRENO" in p for p in llm.prompts)
