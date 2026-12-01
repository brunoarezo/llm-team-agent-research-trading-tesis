"""El orden de las dos rondas respecto de los gates (decisions/0095).

Si la sonda corriera antes que los gates, se gastarían dos llamadas y un
backtest en estrategias ya muertas. Si el auto-veto corriera antes que la ronda
2, el STRONG_REJECT seguiría siendo inapelable y no habría debate.
"""

from __future__ import annotations

import pytest

from team_agent.graph.session import ejecutar_debate
from tests.agents.test_challenger_debate import _optimizer, _report
from tests.agents.test_evaluator_ronda2 import _Backtest


class _LLMFalso:
    """Cuenta las llamadas: es lo que revela si se corrió una ronda de más."""

    def __init__(self, *respuestas: str):
        self.respuestas = list(respuestas) or ["una narrativa"]
        self.prompts: list[str] = []

    def complete(self, prompt: str, **kw) -> str:
        self.prompts.append(prompt)
        i = min(len(self.prompts) - 1, len(self.respuestas) - 1)
        return self.respuestas[i]


class _Clientes:
    """El mínimo de `TeamClients` que `ejecutar_debate` toca."""

    def __init__(self, challenger: _LLMFalso, evaluator: _LLMFalso):
        self.challenger, self.evaluator = challenger, evaluator


CHALLENGER_R2 = """{"overfitting_risk":"LOW","regime_dependency_risk":"LOW",
"cost_fragility_risk":"LOW","concentration_risk":"LOW","decay_risk":"LOW",
"lookahead_risk":"LOW","overall_verdict":"NEUTRAL",
"key_argument":"la medicion desactiva mi objecion","objecion":null}"""


def _challenger_r1(objecion=None):
    from team_agent.schemas.evaluation import ChallengerOutput
    return ChallengerOutput(
        overfitting_risk="LOW", regime_dependency_risk="HIGH",
        cost_fragility_risk="LOW", concentration_risk="LOW",
        decay_risk="LOW", lookahead_risk="LOW",
        overall_verdict="STRONG_REJECT",
        key_argument="solo funciona en el tramo alcista",
        objecion=objecion)


def _objecion():
    from team_agent.schemas.evaluation import ObjecionFalsable
    return ObjecionFalsable(
        eje="regimen", sonda="subperiodo", parametro=3, umbral=0.8,
        direccion="por_encima", enunciado="solo funciona en el tramo alcista")


def _objecion_que_su_prueba_refuta():
    """El caso peligroso, y el único donde el defecto se ve.

    Con `refutada=True`, si el veredicto de la ronda 2 llegara igual al de la
    ronda 1, `rastro_del_debate` narra «SOSTUVO la objeción: no honró lo que
    había declarado de antemano». El umbral está puesto para que la sonda de
    `_ctx()` (que da ≈ -9.79) quede por encima y refute.
    """
    from team_agent.schemas.evaluation import ObjecionFalsable
    return ObjecionFalsable(
        eje="regimen", sonda="subperiodo", parametro=3, umbral=-20.0,
        direccion="por_encima", enunciado="solo funciona en el tramo alcista")


def _ctx():
    from tests.backtesting.test_sondas import _ctx as ctx_de_sondas
    return ctx_de_sondas()


def _memoria():
    from team_agent.schemas.memory import TeamMemory
    return TeamMemory(team_name="claude-cli")


def _corre(challenger, ctx, modo, challenger_llm=None):
    ch = challenger_llm or _LLMFalso(CHALLENGER_R2)
    ev = _LLMFalso("resiste el doble de costes")
    debate = ejecutar_debate(
        _optimizer(), _report(), _Backtest(), _memoria(), challenger,
        challenger.overall_verdict if challenger else None,
        ctx, _Clientes(ch, ev), modo)
    return debate, ch, ev


class TestElOrden:
    def test_en_una_pasada_no_se_corre_ninguna_sonda(self):
        """Ni una llamada de más: es la condición de referencia."""
        debate, ch, ev = _corre(_challenger_r1(_objecion()), _ctx(), "una_pasada")
        assert debate.resultado_sonda is None
        assert ch.prompts == []           # el Challenger no habló dos veces
        assert len(ev.prompts) == 1       # solo la narrativa de la ronda 1
        assert debate.challenger_final.overall_verdict == "STRONG_REJECT"

    def test_sin_objecion_falsable_no_hay_ronda_2(self):
        """El Challenger no supo proponer una prueba que resolviera su duda."""
        debate, ch, ev = _corre(_challenger_r1(None), _ctx(), "arbitrado")
        assert debate.resultado_sonda is None
        assert ch.prompts == []
        assert len(ev.prompts) == 1

    def test_una_estrategia_de_par_no_recibe_sonda(self):
        """Limitación declarada: las sondas son de un solo instrumento.
        `ctx_sonda=None` es como `session.py` lo señala."""
        debate, ch, _ = _corre(_challenger_r1(_objecion()), None, "arbitrado")
        assert debate.resultado_sonda is None
        assert debate.ronda2_dictamino is None, (
            "no hubo ronda 2 que dictaminar: es lo que distingue este caso de "
            "'se intentó y no dictaminó'")
        assert ch.prompts == []

    def test_la_objecion_de_un_par_queda_registrada_aunque_no_se_arbitre(self):
        """El Challenger SÍ supo decir qué lo refutaría; lo que faltó fue el
        contexto para medirlo.

        `objecion_sonda IS NULL` es la definición de la tasa de falsabilidad
        (0095, resultado 2). Si el par se registrara sin objeción, el 30% de
        las estrategias que son de par contaría como «el modelo no supo
        proponer prueba», que es exactamente lo contrario de lo que pasó. Lo
        que dice que no se arbitró es `ronda2_dictamino IS NULL`.
        """
        debate, _, _ = _corre(_challenger_r1(_objecion()), None, "arbitrado")
        assert debate.objecion is not None
        assert debate.objecion.sonda == "subperiodo"
        assert debate.objecion.enunciado
        assert debate.resultado_sonda is None
        assert debate.refutada is None
        assert debate.rastro is None, "sin número no hubo debate que contar"

    def test_con_objecion_se_corre_la_sonda_y_ambos_dictaminan_otra_vez(self):
        debate, ch, ev = _corre(_challenger_r1(_objecion()), _ctx(), "arbitrado")
        assert debate.resultado_sonda is not None
        assert debate.resultado_sonda.sonda == "subperiodo"
        assert len(ch.prompts) == 1
        assert len(ev.prompts) == 2, "una narrativa por ronda"
        assert debate.challenger_final.overall_verdict == "NEUTRAL"
        assert debate.rastro and "subperiodo" in debate.rastro

    def test_si_la_ronda_2_falla_el_formato_vale_el_veredicto_de_la_ronda_1(self):
        """El silencio del modelo no es un permiso (decisions/0022)."""
        roto = _LLMFalso("esto no es JSON ni de lejos")
        debate, _, _ = _corre(_challenger_r1(_objecion()), _ctx(), "arbitrado",
                              challenger_llm=roto)
        assert debate.challenger_final.overall_verdict == "STRONG_REJECT"

    def test_el_veredicto_de_la_ronda_1_se_conserva_aunque_cambie(self):
        """La tasa de desacuerdo de 0023 se mide sobre la ronda 1: si se pisara
        con el final, esa variable dejaría de existir. Y sin los dos veredictos
        no hay tasa de retractación."""
        debate, _, _ = _corre(_challenger_r1(_objecion()), _ctx(), "arbitrado")
        assert debate.verdict_r1 == "STRONG_REJECT"
        assert debate.challenger_final.overall_verdict == "NEUTRAL"


class TestElAutoVetoYaNoEsInapelable:
    def test_un_strong_reject_refutado_deja_de_vetar(self):
        """Es el arreglo, en una línea: la objeción tiene que sobrevivir a su
        propia prueba antes de matar la estrategia."""
        from team_agent.agents.risk_manager import auto_veto_challenger
        debate, _, _ = _corre(_challenger_r1(_objecion()), _ctx(), "arbitrado")
        assert auto_veto_challenger(debate.challenger_final) == []


class TestLoQueQuedaEscrito:
    """El acoplamiento entre `ResultadoDebate` y la persistencia es por
    nombre de atributo: `save_validation_report` lee `debate.objecion.sonda`
    y compañía sin importar el tipo. Renombrar un campo aquí no rompería
    nada — dejaría de escribirse en silencio y el brazo correría sin los
    datos de los que salen los tres resultados de 0095."""

    def test_la_fila_de_validacion_lleva_el_debate_de_verdad(self, tmp_path):
        from team_agent.persistence.db import init_db
        from team_agent.persistence.session_io import save_validation_report

        debate, _, _ = _corre(_challenger_r1(_objecion()), _ctx(), "arbitrado")
        conn = init_db(tmp_path / "e.db")
        save_validation_report(
            conn, "MOME_xauusd_1h_abc12345", _report(), [],
            debate.challenger_final.overall_verdict, True, 0, 7,
            "arbitrado", debate)

        fila = conn.execute("SELECT * FROM validation_reports").fetchone()
        assert fila["debate_mode"] == "arbitrado"
        assert fila["challenger_verdict_r1"] == "STRONG_REJECT"
        assert fila["challenger_verdict"] == "NEUTRAL", (
            "la columna de siempre sigue siendo el veredicto FINAL")
        assert fila["objecion_eje"] == "regimen"
        assert fila["objecion_sonda"] == "subperiodo"
        assert fila["objecion_umbral"] == pytest.approx(0.8)
        assert fila["objecion_direccion"] == "por_encima"
        assert fila["objecion_enunciado"]
        assert fila["sonda_valor"] is not None
        assert fila["sonda_detalle"] and "tramo_1" in fila["sonda_detalle"]
        assert fila["objecion_refutada"] in (0, 1)

    def test_la_objecion_de_un_par_llega_a_la_fila(self, tmp_path):
        """La fila de un par tiene que decir «supo proponer prueba, no se pudo
        correr», no «no supo proponer prueba»."""
        from team_agent.persistence.db import init_db
        from team_agent.persistence.session_io import save_validation_report

        debate, _, _ = _corre(_challenger_r1(_objecion()), None, "arbitrado")
        conn = init_db(tmp_path / "e.db")
        save_validation_report(
            conn, "MOME_xauusd_1h_abc12345", _report(), [],
            debate.challenger_final.overall_verdict, True, 0, 7,
            "arbitrado", debate)

        fila = conn.execute("SELECT * FROM validation_reports").fetchone()
        assert fila["objecion_sonda"] == "subperiodo"
        assert fila["objecion_umbral"] == pytest.approx(0.8)
        assert fila["sonda_valor"] is None
        assert fila["objecion_refutada"] is None
        assert fila["ronda2_dictamino"] is None, (
            "es la columna que dice que no se arbitró; la objeción NO es la "
            "que tiene que quedar en NULL")


# --------------------------------------------------------------------------
# El orden DENTRO de `_process_idea`, que es el entregable de la tarea.
#
# Los tests de arriba llaman a `ejecutar_debate` directamente, así que ninguno
# ejecuta el bloque de orquestación real: con ellos solos, mover `gates_puros`
# por debajo de `ejecutar_debate`, o devolver el auto-veto a su sitio de antes,
# pasaba en verde. Estos corren `_process_idea` de verdad —coder, optimizer,
# backtest, gates y trío incluidos— sobre datos sintéticos, y fallan bajo
# cualquiera de las dos regresiones.
# --------------------------------------------------------------------------

import json

import numpy as np
import pandas as pd

from team_agent.agents import risk_manager as RM
from team_agent.backtesting.walk_forward import split_is_oos
from team_agent.graph import session as ses
from team_agent.graph.session import DROPPED_AT_GATES, TeamClients
from team_agent.schemas.strategy import StrategyIdea

IDEA = {
    "name": "Reversión simple", "source": "self-generated",
    "type": "mean_reversion", "rationale": "vuelve a la media",
    "entry_condition": "precio bajo la media",
    "exit_condition": "precio sobre la media",
    "instruments": ["xauusd"], "timeframe": "1h", "risk_profile": "moderate",
    "regime_fit": ["sideways"], "param_hints": {},
}

CODIGO = """```python
import pandas as pd

PARAM_SPACE = {"periodo": (5, 30, "int")}


def indicators(df, periodo):
    media = df["close"].rolling(periodo).mean()
    return pd.DataFrame({"media": media, "distancia": df["close"] - media})


def generate_signals(df, periodo):
    ind = indicators(df, periodo)
    return (ind["distancia"] < 0).fillna(False), (ind["distancia"] > 0).fillna(False)
```"""

# Ronda 1: STRONG_REJECT **con** objeción falsable. Es el caso que el brazo
# `arbitrado` existe para arbitrar: hoy ese veredicto mata la estrategia sin
# que el Risk Manager llegue a verla.
CHALLENGER_R1_JSON = json.dumps({
    "overfitting_risk": "LOW", "regime_dependency_risk": "HIGH",
    "cost_fragility_risk": "LOW", "concentration_risk": "LOW",
    "decay_risk": "LOW", "lookahead_risk": "LOW",
    "overall_verdict": "STRONG_REJECT",
    "key_argument": "solo funciona en el tramo alcista",
    "objecion": {"eje": "regimen", "sonda": "subperiodo", "parametro": 3,
                 "umbral": 0.0, "direccion": "por_encima",
                 "enunciado": "solo funciona en el tramo alcista"},
})

RIESGO_JSON = json.dumps({
    "decision": "APPROVE", "reason": "el debate resolvió la objeción",
    "veto_scope": None, "position_size_hint": 0.1,
})


class _LLMPorRol:
    """Responde según a qué rol pertenece el prompt, y deja el rastro.

    El orden de las marcas importa: los prompts de ronda 2 de LOS DOS roles
    CONTIENEN el de su ronda 1 —es lo que les permite volver a dictaminar
    sobre la evidencia entera—, así que la marca de la segunda se busca antes
    y solo puede ser algo que la ronda 1 no diga.
    """

    MARCAS = (
        ("Escribe una estrategia", "coder"),
        ("AHORA HAY UN DATO MÁS QUE NO TENÍAS", "challenger_r2"),
        ("RAZONES PARA RECHAZAR", "challenger_r1"),
        ("MEDICIÓN ADICIONAL", "evaluator_r2"),
        ("Resume esta estrategia", "evaluator_r1"),
        ("Decide si esta estrategia entra", "risk_manager"),
    )

    def __init__(self, respuestas: dict[str, str]):
        self.respuestas, self.roles = respuestas, []
        self.prompts: dict[str, list[str]] = {}

    def complete(self, prompt: str, **kw) -> str:
        for marca, rol in self.MARCAS:
            if marca in prompt:
                self.roles.append(rol)
                self.prompts.setdefault(rol, []).append(prompt)
                return self.respuestas.get(rol, "")
        self.roles.append("desconocido")
        return ""


class _Proveedor:
    """Un único split sintético con ciclos, para cualquier instrumento."""

    def __init__(self):
        n = 8000
        x = np.arange(n)
        close = 100 + 8 * np.sin(x / 4) + x * 0.002
        df = pd.DataFrame(
            {"open": close, "high": close + 0.4, "low": close - 0.4,
             "close": close, "volume": np.ones(n)},
            index=pd.date_range("2024-01-01", periods=n, freq="1h"))
        self._split = split_is_oos(df, 0.5, embargo_bars=40)

    def get(self, symbol, timeframe):
        return self._split


def _clientes(llm) -> TeamClients:
    return TeamClients(orchestrator=llm, researcher=llm, coder=llm,
                       evaluator=llm, challenger=llm, risk_manager=llm)


def _corre_una_idea(monkeypatch, gates_devuelven: list[str]):
    """Corre `_process_idea` entera y devuelve (outcome, rastro, llm).

    `rastro` es la lista de hitos EN EL ORDEN EN QUE OCURRIERON: es el
    entregable de esta tarea y lo único que distingue el orden correcto del
    que gasta una sonda y dos llamadas en una estrategia ya vetada.
    """
    rastro: list[str] = []

    def gates_espia(*a, **k):
        rastro.append("gates_puros")
        return list(gates_devuelven)

    # Se parchea en los DOS sitios: `session` la importó por nombre y
    # `deterministic_veto` la busca en su propio módulo. Así la regresión que
    # devuelve el auto-veto a `deterministic_veto` se mide contra los mismos
    # gates y falla por lo que se quiere medir, no por otros gates.
    monkeypatch.setattr(ses, "veto_reasons", gates_espia)
    monkeypatch.setattr(RM, "veto_reasons", gates_espia)

    real_debate = ses.ejecutar_debate

    def debate_espia(*a, **k):
        rastro.append("ejecutar_debate")
        return real_debate(*a, **k)

    monkeypatch.setattr(ses, "ejecutar_debate", debate_espia)

    real_riesgo = ses.run_risk_manager

    def riesgo_espia(*a, **k):
        rastro.append("run_risk_manager")
        return real_riesgo(*a, **k)

    monkeypatch.setattr(ses, "run_risk_manager", riesgo_espia)

    llm = _LLMPorRol({
        "coder": CODIGO,
        "challenger_r1": CHALLENGER_R1_JSON,
        "challenger_r2": CHALLENGER_R2,
        "evaluator_r1": "narrativa de la primera lectura",
        "evaluator_r2": "narrativa con la medición ya hecha",
        "risk_manager": RIESGO_JSON,
    })
    outcome = ses._process_idea(
        StrategyIdea(**IDEA), _Proveedor(), _clientes(llm), _memoria(), 1,
        modo_debate="arbitrado")
    return outcome, rastro, llm


class TestElOrdenRealDeProcessIdea:
    """El bloque de orquestación, corrido de verdad.

    Sin estos tests el entregable de la tarea —el orden— no estaba fijado por
    nada: los de arriba llaman a `ejecutar_debate` a mano y pasan en verde con
    el bloque reordenado.
    """

    def test_si_los_gates_vetan_no_se_debate_nada(self, monkeypatch):
        """Los gates puros deciden ANTES: sobre una estrategia ya muerta no se
        gasta el backtest de la sonda ni dos llamadas al modelo (0095)."""
        outcome, rastro, llm = _corre_una_idea(monkeypatch, ["sharpe insuficiente"])

        assert "gates_puros" in rastro
        assert "ejecutar_debate" not in rastro, (
            "los gates ya habían vetado: la sonda y la ronda 2 no debían correr")
        assert outcome.risk_manager_consulted is False
        assert llm.roles.count("risk_manager") == 0, (
            "con gates que vetan no se consulta al modelo que decide")
        assert llm.roles.count("challenger_r2") == 0
        assert llm.roles.count("evaluator_r2") == 0
        assert llm.roles.count("evaluator_r1") == 1, (
            "la narrativa de la ronda 1 sí se escribe: el análisis la necesita")
        assert outcome.dropped_at == DROPPED_AT_GATES

    def test_los_gates_puros_corren_antes_que_el_debate(self, monkeypatch):
        """Y también cuando no vetan, que es donde se ve el orden puro."""
        _, rastro, _ = _corre_una_idea(monkeypatch, [])
        assert rastro.index("gates_puros") < rastro.index("ejecutar_debate")
        assert rastro.index("ejecutar_debate") < rastro.index("run_risk_manager")

    def test_un_strong_reject_refutado_llega_al_risk_manager(self, monkeypatch):
        """El arreglo entero, de punta a punta: el auto-veto se evalúa sobre el
        veredicto de la ronda 2, así que el STRONG_REJECT de la ronda 1 abre el
        debate en vez de cerrarlo. Si volviera a aplicarse sobre la ronda 1,
        `risk_manager_consulted` sería False y el brazo no mediría nada."""
        outcome, rastro, llm = _corre_una_idea(monkeypatch, [])

        assert outcome.challenger_verdict_r1 == "STRONG_REJECT"
        assert outcome.challenger_verdict == "NEUTRAL", "la ronda 2 se retractó"
        assert outcome.risk_manager_consulted is True
        assert "run_risk_manager" in rastro
        assert llm.roles.count("challenger_r2") == 1
        assert llm.roles.count("evaluator_r2") == 1
        assert outcome.approved is True

    def test_el_rastro_del_debate_llega_al_prompt_del_risk_manager(self, monkeypatch):
        """Lo que informa a quien decide no es el veredicto final sino si el
        Challenger honró el criterio que él mismo fijó antes de ver el número.
        Si el rastro no viajara, el Risk Manager decidiría sin saber que hubo
        debate."""
        _, _, llm = _corre_una_idea(monkeypatch, [])
        prompt = llm.prompts["risk_manager"][0]
        assert "subperiodo" in prompt


class TestElModoDeDebateSeValida:
    """`replica` está declarado y no implementado: una corrida no puede
    creerse de un brazo y ser de otro (config/debate.py)."""

    def test_run_session_rechaza_un_modo_no_implementado(self):
        """Sin esta guarda, `replica` correría `una_pasada` y estamparía
        `debate_mode='replica'` en cada fila."""
        with pytest.raises(NotImplementedError):
            ses.run_session("kimi", 1, _memoria(), None, None, n_ideas=1,
                            modo_debate="replica")

    def test_run_session_rechaza_un_modo_inexistente(self):
        with pytest.raises(ValueError):
            ses.run_session("kimi", 1, _memoria(), None, None, n_ideas=1,
                            modo_debate="arbitrao")

    def test_falla_antes_de_gastar_una_sola_llamada(self):
        """Se valida lo primero de todo: una corrida mal declarada no puede
        haber empezado a escribir en la base cuando salta."""
        llm = _LLMPorRol({})
        with pytest.raises(NotImplementedError):
            ses.run_session("kimi", 1, _memoria(), _clientes(llm), _Proveedor(),
                            n_ideas=1, modo_debate="replica")
        assert llm.roles == []


class TestLaSegundaRondaNoTumbaLaIdea:
    """Una excepción en la ronda 2 no puede costar el juicio que `una_pasada`
    sí habría completado: eso sería una diferencia de tasa de caída entre
    brazos que no viene del debate."""

    def test_si_la_sonda_revienta_vale_el_dictamen_de_la_ronda_1(self, monkeypatch):
        def revienta(*a, **k):
            raise RuntimeError("la sonda se quedó sin barras")

        monkeypatch.setattr(ses, "correr_sonda", revienta)
        debate, ch, ev = _corre(_challenger_r1(_objecion()), _ctx(), "arbitrado")
        assert debate.challenger_final.overall_verdict == "STRONG_REJECT"
        assert debate.evaluator_final is not None
        assert debate.resultado_sonda is None
        assert debate.rastro is None, "sin número no hay rastro que contar"
        assert ch.prompts == []

    def test_si_la_ronda_2_del_challenger_revienta_no_se_pierde_la_idea(
            self, monkeypatch):
        def revienta(*a, **k):
            raise RuntimeError("el cliente se cayó")

        monkeypatch.setattr(ses, "run_challenger_ronda2", revienta)
        debate, _, ev = _corre(_challenger_r1(_objecion()), _ctx(), "arbitrado")
        assert debate.challenger_final.overall_verdict == "STRONG_REJECT"
        assert debate.resultado_sonda is not None, (
            "la sonda sí llegó a correr: su medición no se tira")
        assert debate.objecion is not None
        assert len(ev.prompts) == 1, "la ronda 2 del Evaluator no llegó a correr"


class TestUnaRondaDosQueNoDictaminoNoEsUnChallengerDeshonesto:
    """El defecto que arreglan estos tests, dicho entero.

    Cuando la ronda 2 no llega a dictaminar —revienta, o no consigue el
    formato— vale el veredicto de la ronda 1. Antes se le pasaba ESE veredicto
    a `rastro_del_debate` como si fuera el de la ronda 2, así que con la sonda
    refutando la objeción salía la rama «su criterio se cumplió y aun así
    SOSTUVO la objeción: no honró lo que había declarado de antemano».

    Es decir: un fallo de infraestructura se le narraba al modelo que decide
    como una afirmación sobre la fiabilidad del rol adversarial. Y la misma
    confusión llegaba a la base — la fila quedaba indistinguible de un
    Challenger que de verdad sostuvo su objeción contra su propia prueba, que
    es el resultado más fuerte del brazo (decisions/0095).
    """

    NO_HONRO = "SOSTUVO"

    def _revienta(self, monkeypatch):
        def revienta(*a, **k):
            raise RuntimeError("el cliente se cayó")
        monkeypatch.setattr(ses, "run_challenger_ronda2", revienta)
        return _corre(_challenger_r1(_objecion_que_su_prueba_refuta()),
                      _ctx(), "arbitrado")[0]

    def _formato_roto(self):
        roto = _LLMFalso("esto no es JSON ni de lejos")
        return _corre(_challenger_r1(_objecion_que_su_prueba_refuta()),
                      _ctx(), "arbitrado", challenger_llm=roto)[0]

    def test_el_caso_se_monta_de_verdad(self):
        """Si la sonda dejara de refutar, los dos tests de abajo pasarían por
        la razón equivocada: la rama del «SOSTUVO» ni se evaluaría."""
        debate = self._formato_roto()
        assert debate.refutada is True, (
            "sin refutación medida no hay acusación posible y el test no mide nada")
        assert debate.verdict_r1 == debate.challenger_final.overall_verdict, (
            "vale el veredicto de la ronda 1: es lo que hacía indistinguible la fila")

    def test_si_revienta_el_rastro_no_acusa_al_challenger(self, monkeypatch):
        debate = self._revienta(monkeypatch)
        assert debate.rastro is not None, "la sonda corrió: hay número que contar"
        assert self.NO_HONRO not in debate.rastro
        assert "la ronda 2 no produjo un veredicto" in debate.rastro
        assert "sin dictamen" in debate.rastro, (
            "y el veredicto «después» no se enseña como si fuera un valor")

    def test_si_falla_el_formato_el_rastro_tampoco_acusa(self):
        debate = self._formato_roto()
        assert debate.rastro is not None
        assert self.NO_HONRO not in debate.rastro
        assert "la ronda 2 no produjo un veredicto" in debate.rastro

    def test_los_dos_modos_de_fallo_se_registran_igual(self, monkeypatch):
        """Excepción y fallo de formato son el mismo hecho —no hubo segundo
        dictamen— y tienen que dejar el mismo dato."""
        assert self._formato_roto().ronda2_dictamino is False
        assert self._revienta(monkeypatch).ronda2_dictamino is False

    def test_si_la_sonda_revienta_tampoco_dictamino(self, monkeypatch):
        def revienta(*a, **k):
            raise RuntimeError("la sonda se quedó sin barras")
        monkeypatch.setattr(ses, "correr_sonda", revienta)
        debate, _, _ = _corre(_challenger_r1(_objecion()), _ctx(), "arbitrado")
        assert debate.ronda2_dictamino is False

    def test_una_ronda_2_que_si_dictamina_queda_marcada(self):
        debate, _, _ = _corre(_challenger_r1(_objecion()), _ctx(), "arbitrado")
        assert debate.ronda2_dictamino is True

    def test_sin_ronda_2_el_campo_es_None_y_no_False(self):
        """`None` es «no hubo ronda 2»; `False` es «se intentó y no dictaminó».
        Colapsarlos devolvería la ambigüedad por la otra puerta."""
        for challenger, ctx, modo in (
            (_challenger_r1(_objecion()), _ctx(), "una_pasada"),
            (_challenger_r1(None), _ctx(), "arbitrado"),
            (_challenger_r1(_objecion()), None, "arbitrado"),
        ):
            debate, _, _ = _corre(challenger, ctx, modo)
            assert debate.ronda2_dictamino is None, (modo, ctx is None)

    def test_el_veredicto_final_no_se_toca(self):
        """El arreglo cambia lo que se NARRA y lo que se registra, no la
        decisión: sin segundo dictamen sigue valiendo el de la ronda 1."""
        assert self._formato_roto().challenger_final.overall_verdict == "STRONG_REJECT"


class TestLaFilaDistingueLosDosCasos:
    """La columna existe para que el análisis pueda separarlos. Si no llegara
    a la base, el arreglo del rastro no serviría de nada: la tasa de
    retractación se calcula sobre las filas, no sobre los logs."""

    def _fila(self, tmp_path, debate, nombre="e.db"):
        from team_agent.persistence.db import init_db
        from team_agent.persistence.session_io import save_validation_report

        conn = init_db(tmp_path / nombre)
        save_validation_report(
            conn, "MOME_xauusd_1h_abc12345", _report(), [],
            debate.challenger_final.overall_verdict, True, 0, 7,
            "arbitrado", debate)
        return conn.execute("SELECT * FROM validation_reports").fetchone()

    def test_la_ronda_2_caida_y_la_sostenida_no_son_la_misma_fila(self, tmp_path):
        obj = _objecion_que_su_prueba_refuta()
        roto = _LLMFalso("esto no es JSON ni de lejos")
        caida, _, _ = _corre(_challenger_r1(obj), _ctx(), "arbitrado",
                             challenger_llm=roto)
        dictamino, _, _ = _corre(_challenger_r1(obj), _ctx(), "arbitrado")

        a = self._fila(tmp_path, caida, "caida.db")
        b = self._fila(tmp_path, dictamino, "dictamino.db")

        # Sin la columna serían indistinguibles en todo lo que el análisis mira
        # del debate salvo el veredicto final — y con un Challenger que de
        # verdad sostiene su objeción, ni siquiera en eso.
        for col in ("challenger_verdict_r1", "objecion_sonda", "sonda_valor",
                    "objecion_refutada"):
            assert a[col] == b[col], col
        assert a["objecion_refutada"] == 1
        assert a["ronda2_dictamino"] == 0
        assert b["ronda2_dictamino"] == 1

    def test_sin_ronda_2_la_columna_queda_en_NULL(self, tmp_path):
        """Igual que las filas anteriores a la migración (decisions/0096): no
        hubo ronda 2, y un 0 diría que se intentó y falló."""
        debate, _, _ = _corre(_challenger_r1(_objecion()), _ctx(), "una_pasada")
        assert self._fila(tmp_path, debate)["ronda2_dictamino"] is None


class TestSinSaldoNoSeAbsorbe:
    """decisions/0051: sin saldo ninguna llamada posterior va a funcionar, así
    que tragárselo produce veinte fallos idénticos ocultando que lo único que
    hace falta es recargar. `session.py` lo dice explícitamente en `_una`, y la
    guarda de la ronda 2 lo contradecía con un `except Exception` pelado."""

    def _sin_saldo(self, *a, **k):
        from team_agent.llm.client import SinSaldo
        raise SinSaldo("la cuenta se quedó sin crédito")

    def test_la_guarda_de_la_ronda_2_lo_deja_pasar(self, monkeypatch):
        from team_agent.llm.client import SinSaldo
        monkeypatch.setattr(ses, "run_challenger_ronda2", self._sin_saldo)
        with pytest.raises(SinSaldo):
            _corre(_challenger_r1(_objecion()), _ctx(), "arbitrado")

    def test_tampoco_lo_absorbe_si_revienta_la_sonda(self, monkeypatch):
        from team_agent.llm.client import SinSaldo
        monkeypatch.setattr(ses, "correr_sonda", self._sin_saldo)
        with pytest.raises(SinSaldo):
            _corre(_challenger_r1(_objecion()), _ctx(), "arbitrado")

    def test_el_auto_veto_no_alcanza_a_relanzarlo(self, monkeypatch):
        """El caso que rompe el «ya lo relanza el Risk Manager».

        Tragado el `SinSaldo`, `challenger_final` se queda en el STRONG_REJECT
        de la ronda 1, el auto-veto dispara y `run_risk_manager` devuelve el
        VETO sin tocar el modelo: nadie vuelve a llamar al proveedor y la falta
        de saldo queda absorbida del todo. La sesión seguiría veinte ideas más
        escribiendo filas de un debate que no ocurrió, con la ronda 2 caída
        contada como «el Challenger sostuvo su objeción».
        """
        from team_agent.llm.client import SinSaldo
        monkeypatch.setattr(ses, "run_challenger_ronda2", self._sin_saldo)
        with pytest.raises(SinSaldo):
            _corre_una_idea(monkeypatch, [])
