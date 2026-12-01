"""Una respuesta cortada debe decir que se cortó, no inventar otro fallo.

Es el síntoma más engañoso visto hasta ahora: el modelo abre ```python, se
queda sin tokens y nunca cierra el bloque. El extractor no encuentra nada y
devuelve cadena vacía, así que el Coder informaba de "falta la función
obligatoria 'indicators'" —cuando el modelo no había olvidado nada— y gastaba
sus tres intentos repitiendo el mismo error (decisions/0038).
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from team_agent.agents.coder import run_coder
from team_agent.llm.client import RespuestaTruncada
from team_agent.llm.structured import ask_structured
from team_agent.schemas.strategy import StrategyIdea

CODIGO_BUENO = '''```python
import pandas as pd

PARAM_SPACE = {"periodo": (5, 30, "int")}


def indicators(df, periodo):
    m = df["close"].rolling(periodo).mean()
    return pd.DataFrame({"media": m, "dist": df["close"] - m})


def generate_signals(df, periodo):
    i = indicators(df, periodo)
    return (i["dist"] > 0).fillna(False), (i["dist"] < 0).fillna(False)
```'''

# Como llega de verdad una respuesta cortada: el bloque abre y no cierra.
PARCIAL = '```python\nimport pandas as pd\n\nPARAM_SPACE = {"peri'


class LLMQueSeCorta:
    def __init__(self, *respuestas):
        self.respuestas = list(respuestas)
        self.i = 0
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        r = self.respuestas[min(self.i, len(self.respuestas) - 1)]
        self.i += 1
        if isinstance(r, RespuestaTruncada):
            raise r
        return r


@pytest.fixture
def idea():
    return StrategyIdea(
        name="x", source="self-generated", type="momentum", rationale="r",
        entry_condition="a", exit_condition="b", instruments=["xauusd"],
        timeframe="1h", risk_profile="moderate", regime_fit=["bull"], param_hints={},
    )


@pytest.fixture
def ohlcv():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(1)
    n = 300
    close = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)),
                      index=pd.date_range("2020-01-01", periods=n, freq="h"))
    return pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                         "close": close, "volume": 1000.0})


class TestElCoder:
    def test_informa_del_corte_y_no_de_funciones_que_faltan(self, idea, ohlcv):
        corte = RespuestaTruncada(PARCIAL, 16000)
        r = run_coder(idea, LLMQueSeCorta(corte), ohlcv)

        assert not r.ok
        assert "se cortó" in r.failure_reason
        assert "16000" in r.failure_reason
        assert "indicators" not in r.failure_reason, (
            "diagnosticar funciones que faltan manda al modelo a arreglar lo que "
            "no estaba roto"
        )

    def test_el_reintento_le_pide_codigo_mas_corto(self, idea, ohlcv):
        llm = LLMQueSeCorta(RespuestaTruncada(PARCIAL, 16000), CODIGO_BUENO)
        r = run_coder(idea, llm, ohlcv)

        assert r.ok, "debe recuperarse en el segundo intento"
        assert "se cortó" in llm.prompts[1]
        assert "menos código" in llm.prompts[1]

    def test_el_texto_parcial_se_conserva_como_intento(self, idea, ohlcv):
        """Es evidencia de qué estaba escribiendo el modelo, y se persiste."""
        r = run_coder(idea, LLMQueSeCorta(RespuestaTruncada(PARCIAL, 16000)), ohlcv)
        assert r.attempts[0].source == PARCIAL

    def test_agota_los_intentos_si_siempre_se_corta(self, idea, ohlcv):
        r = run_coder(idea, LLMQueSeCorta(RespuestaTruncada(PARCIAL, 16000)), ohlcv)
        assert len(r.attempts) == 3


class Ideas(BaseModel):
    nombre: str


class TestLaSalidaEstructurada:
    def test_un_json_cortado_no_se_reporta_como_campo_que_falta(self):
        """Decirle "falta el campo X" le manda a corregir algo que sí escribió."""
        llm = LLMQueSeCorta(RespuestaTruncada('{"nom', 16000),
                            '{"nombre": "vale"}')
        r = ask_structured(llm, "dame algo", Ideas)

        assert r.ok and r.value.nombre == "vale"
        assert "se cortó" in llm.prompts[1]

    def test_si_siempre_se_corta_devuelve_fallo_no_excepcion(self):
        r = ask_structured(llm := LLMQueSeCorta(RespuestaTruncada("{", 16000)),
                           "dame algo", Ideas)
        assert not r.ok
        assert llm.i >= 2, "debe haber reintentado"


class TestSinSaldo:
    """Un 429 de cuota agotada no es un 429 de motor sobrecargado.

    Llegan con el mismo código pero son opuestos: la sobrecarga se pasa sola y
    el reintento tiene sentido; la falta de saldo no se arregla esperando y
    ninguna llamada posterior va a funcionar (decisions/0051).
    """

    @pytest.mark.parametrize("mensaje,es_saldo", [
        ("Error code: 429 - Your account is suspended due to insufficient "
         "balance, please recharge", True),
        ("Error code: 429 - exceeded_current_quota_error", True),
        ("Error code: 429 - insufficient_quota", True),
        ("Error code: 429 - The engine is currently overloaded, try again", False),
        ("Connection timeout", False),
        ("Error code: 500 - internal error", False),
    ])
    def test_distingue_los_dos_casos(self, mensaje, es_saldo):
        from team_agent.llm.client import _es_sin_saldo

        assert _es_sin_saldo(Exception(mensaje)) is es_saldo

    def test_el_mensaje_dice_que_hay_que_recargar(self):
        """El diagnóstico no puede quedar enterrado en una traza de red."""
        from team_agent.llm.client import SinSaldo

        e = SinSaldo("la cuenta de kimi no tiene saldo: hay que recargarla")
        assert "recargar" in str(e)

    def test_la_sesion_NO_lo_absorbe(self, monkeypatch):
        """Tragárselo produciría veinte fallos idénticos ocultando la causa."""
        import pandas as pd

        from team_agent.graph import session as ses
        from team_agent.llm.client import SinSaldo
        from team_agent.schemas.memory import TeamMemory
        from team_agent.schemas.strategy import StrategyIdea

        ideas = [StrategyIdea(
            name=f"i{i}", source="self-generated", type="momentum", rationale="r",
            entry_condition="a", exit_condition="b", instruments=["xauusd"],
            timeframe="1h", risk_profile="moderate", regime_fit=["bull"],
            param_hints={}) for i in range(3)]

        monkeypatch.setattr(ses, "run_orchestrator", lambda *a, **k: type(
            "B", (), {"mode": "exploration", "focus_hint": "-"})())
        monkeypatch.setattr(ses, "run_researcher", lambda *a, **k: type(
            "R", (), {"ideas": ideas, "duplicates_dropped": 0,
                      "similar_to_vetoed": 0, "off_universe_dropped": 0,
                      "web_ratio": 0.5, "format_failures": 0})())
        monkeypatch.setattr(ses, "_process_idea",
                            lambda *a, **k: (_ for _ in ()).throw(SinSaldo("sin saldo")))

        class _Split:
            def __init__(self):
                idx = pd.date_range("2018-01-01", periods=10, freq="h")
                self.in_sample = pd.DataFrame({"close": range(10)}, index=idx)
                self.out_of_sample = self.in_sample
                self.cut = idx[5]

        class _Prov:
            def get(self, s, t):
                return _Split()

        with pytest.raises(SinSaldo):
            ses.run_session("kimi", 1, TeamMemory(team_name="kimi"),
                            ses.TeamClients(*[object()] * 6), _Prov(), n_ideas=3)
