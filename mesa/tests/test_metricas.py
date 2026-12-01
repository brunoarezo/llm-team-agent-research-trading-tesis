"""Lo que se mide de una sesión de la mesa (decisions/0152, 0158)."""
import json

import pytest

from mesa.contexto import ContextoMesa
from mesa.informe import Descartada, DiagnosticoForense, EnvioDeclarado, InformeMesa, ReglaCandidata
from mesa.metricas import MetricasMesa, contar_subagentes, medir, turnos_del_lider
from team_agent.graph.session import StrategyOutcome
from team_agent.schemas.strategy import StrategyIdea

IDEA = StrategyIdea(name="n", source="self-generated", type="mean_reversion", rationale="r",
                    entry_condition="e", exit_condition="x", instruments=["xauusd"],
                    timeframe="1h", risk_profile="moderate", regime_fit=[], param_hints={})


def _agent(id_, tipo):
    return {"type": "assistant", "parent_tool_use_id": None, "message": {"content": [
        {"type": "tool_use", "id": id_, "name": "Agent",
         "input": {"subagent_type": tipo, "prompt": "p", "run_in_background": False}}]}}


def _resultado(id_, tokens):
    return {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": id_, "content": [
            {"type": "text", "text": "{...}"},
            {"type": "text", "text": f"agentId: x\n<usage>subagent_tokens: {tokens}\ntool_uses: 3</usage>"}]}]}}


@pytest.fixture
def transcript(tmp_path):
    eventos = [
        {"type": "system", "subtype": "init"},
        _agent("a1", "investigador"), _resultado("a1", 40000),
        _agent("a2", "esceptico_estadistico"), _agent("a3", "esceptico_operativo"),
        _resultado("a2", 12000), _resultado("a3", 11000),
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "otro",
                                                  "content": "subagent_tokens: 999"}]}},
        {"type": "result", "subtype": "success", "num_turns": 17},
    ]
    ruta = tmp_path / "t.jsonl"
    ruta.write_text("\n".join(json.dumps(e) for e in eventos) + "\nno es json\n", encoding="utf-8")
    return ruta


class TestTranscript:
    def test_cuenta_subagentes_por_tipo_y_sus_tokens(self, transcript):
        por_tipo, tokens = contar_subagentes(transcript)
        assert por_tipo == {"investigador": 1, "esceptico_estadistico": 1, "esceptico_operativo": 1}
        assert tokens == 63000, "un tool_result que no es de un Agent no cuenta"

    def test_turnos_del_ultimo_result(self, transcript):
        assert turnos_del_lider(transcript) == 17

    def test_sin_transcript(self, tmp_path):
        assert contar_subagentes(tmp_path / "no.jsonl") == ({}, 0)
        assert turnos_del_lider(tmp_path / "no.jsonl") == 0


def _ctx():
    c = ContextoMesa(datos=None, clients=None, memory=None, store=None, team="claude-mesa",
                     session_number=1, presupuesto=6, modo_memoria="v2", modo_debate="una_pasada",
                     modo_stop="sin_stop", market_regime=None, evaluadas=set())
    for n, sid, aprobada in ((1, "S1", False), (2, "S2", True), (3, "S3", False)):
        c.reservar_envio()
        c.registrar_outcome(n, StrategyOutcome(idea=IDEA, strategy_id=sid, approved=aprobada))
    c.iteraciones = {2: "S1"}
    c.celdas_enviadas = {1: (("reversion", "1h", "xauusd"), "libre"),
                         2: (("reversion", "1h", "xauusd"), "saturada"),
                         3: (("tendencia", "4h", "ndx"), "nueva")}
    c.anotar("consultar_memoria", {}, "{}")
    c.anotar("consultar_memoria", {}, "{}")
    c.n_fichas, c.fichas = 7, {("xauusd", "1h"): object(), ("ndx", "4h"): object()}
    c.n_fichas_en_cache = 5
    c.n_celda_saturada, c.n_idea_invalida = 1, 2
    return c


def _informe():
    forense = DiagnosticoForense(etapa="evaluacion", causa="c", ajuste="debil",
                                 recomendacion="iterar", reformulacion="r", evidencia=["e"])
    return InformeMesa(
        plan_inicial="p", resumen="r", parada="presupuesto_agotado",
        envios=[EnvioDeclarado(strategy_id="S1", hipotesis="h", origen="nueva",
                               puntaje_estadistico=6, puntaje_operativo=6, revisada=False,
                               forense=forense)],
        descartadas_antes_del_laboratorio=[
            Descartada(hipotesis="d1", objecion_decisiva="o", eje="costes",
                       descartada_por="esceptico_operativo"),
            Descartada(hipotesis="d2", objecion_decisiva="o")],
        reglas_candidatas=[ReglaCandidata(pattern="las reversiones en 30min no pagan el spread",
                                          scope={"timeframe": "30min"})])


def test_medir_junta_contexto_informe_y_transcript(transcript):
    m = medir(_ctx(), _informe(), transcript)
    assert isinstance(m, MetricasMesa)
    assert m.n_turnos == 17 and m.tokens_subagentes == 63000
    assert m.n_subagentes["investigador"] == 1 and m.n_forense == 0
    assert m.n_memoria == 2 and m.n_fichas == 7 and m.n_fichas_distintas == 2
    assert m.n_fichas_en_cache == 5
    assert m.n_iteraciones_recomendadas == 1 and m.n_iteraciones_enviadas == 1
    assert m.aprobadas_de_iteracion == 1, "S2 itera S1 y aprobó"
    assert m.n_reglas_candidatas == 1
    assert m.celdas_atacadas == {"reversion 1h xauusd": 2, "tendencia 4h ndx": 1}
    assert m.reparto == {"libre": 1, "saturada": 1, "nueva": 1}
    assert m.n_celda_saturada == 1 and m.n_idea_invalida == 2
    assert m.descartadas_por_eje == {"costes": 1, "otro": 1}
    assert m.descartadas_por_quien == {"esceptico_operativo": 1, "lider": 1}


def test_n_reglas_candidatas_cuenta_tambien_las_de_cada_envio(transcript):
    """Las mismas que llegan al Aprendiz: las del informe y las del forense de
    cada envío, sin repetir patrón."""
    inf = _informe()
    inf.envios[0].forense.regla_candidata = ReglaCandidata(
        pattern="en 4h los cruces lentos no operan", scope={"timeframe": "4h"})
    inf.envios.append(inf.envios[0].model_copy(update={"strategy_id": "S3"}))  # misma regla: no suma
    assert medir(_ctx(), inf, transcript).n_reglas_candidatas == 2


def test_medir_sin_informe(transcript):
    m = medir(_ctx(), None, transcript)
    assert m.n_reglas_candidatas == 0 and m.descartadas_por_eje == {}
    # Las iteraciones son verdad del servidor: no dependen del informe.
    assert m.n_iteraciones_enviadas == 1 and m.aprobadas_de_iteracion == 1


def test_metricas_tiene_defaults():
    m = MetricasMesa()
    assert m.n_turnos == 0 and m.n_subagentes == {} and m.n_fichas_en_cache == 0
