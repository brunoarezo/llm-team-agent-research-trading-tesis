"""Tests del Coder.

Se prueba con un LLM de mentira, porque lo que hay que verificar es todo lo que
rodea a la llamada: que el contrato se compruebe en orden de coste creciente,
que los problemas se reinyecten para que el modelo pueda corregirlos, y que un
código con fuga de futuro no llegue nunca al Optimizer.
"""

import numpy as np
import pandas as pd
import pytest

from team_agent.agents.coder import (
    MAX_RETRIES,
    build_prompt,
    extract_code,
    run_coder,
)
from team_agent.schemas.strategy import StrategyIdea

BUENO = '''```python
import pandas as pd

PARAM_SPACE = {"periodo": (5, 30, "int")}


def indicators(df, periodo):
    media = df["close"].rolling(periodo).mean()
    return pd.DataFrame({"media": media, "distancia": df["close"] - media})


def generate_signals(df, periodo):
    ind = indicators(df, periodo)
    return (ind["distancia"] < 0).fillna(False), (ind["distancia"] > 0).fillna(False)
```'''

CON_FUGA = '''```python
import pandas as pd

PARAM_SPACE = {"periodo": (5, 30, "int")}


def indicators(df, periodo):
    # `periodo` se usa de verdad: si no, la comprobacion de parametros vivos
    # lo cazaria antes del scan y este test dejaria de probar el lookahead.
    futuro = df["close"].shift(-1).rolling(periodo).mean()
    return pd.DataFrame({"futuro": futuro, "delta": futuro - df["close"]})


def generate_signals(df, periodo):
    ind = indicators(df, periodo)
    return (ind["delta"] > 0).fillna(False), (ind["delta"] <= 0).fillna(False)
```'''

SIN_INDICATORS = '''```python
PARAM_SPACE = {"periodo": (5, 30, "int")}


def generate_signals(df, periodo):
    return df["close"] > 0, df["close"] < 0
```'''

NUNCA_DISPARA = '''```python
import pandas as pd

PARAM_SPACE = {"periodo": (5, 30, "int")}


def indicators(df, periodo):
    return pd.DataFrame({"media": df["close"].rolling(periodo).mean()})


def generate_signals(df, periodo):
    nunca = pd.Series(False, index=df.index)
    return nunca, nunca
```'''


class LLMFalso:
    """Devuelve respuestas prefijadas y guarda los prompts recibidos."""

    def __init__(self, *respuestas: str):
        self.respuestas = list(respuestas)
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.respuestas[min(len(self.prompts) - 1, len(self.respuestas) - 1)]


@pytest.fixture
def idea():
    return StrategyIdea(
        name="Reversión simple",
        source="self-generated",
        type="mean_reversion",
        rationale="el precio vuelve a su media",
        entry_condition="precio bajo la media",
        exit_condition="precio sobre la media",
        instruments=["xauusd"], timeframe="1h",
        risk_profile="moderate",
        regime_fit=["sideways"],
        param_hints={},
    )


@pytest.fixture
def ohlcv():
    n = 400
    rng = np.random.default_rng(5)
    close = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)))
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    return pd.DataFrame(
        {"open": close.shift(1).fillna(100).to_numpy(), "high": (close + 1).to_numpy(),
         "low": (close - 1).to_numpy(), "close": close.to_numpy(), "volume": np.ones(n)},
        index=idx,
    )


class TestCaminoFeliz:
    def test_acepta_codigo_valido_al_primer_intento(self, idea, ohlcv):
        r = run_coder(idea, LLMFalso(BUENO), ohlcv)
        assert r.ok
        assert r.retry_count == 0
        assert r.param_space == {"periodo": (5, 30, "int")}
        assert r.failure_reason is None

    def test_extrae_el_codigo_del_bloque_markdown(self):
        assert extract_code("bla\n```python\nx = 1\n```\nbla") == "x = 1"

    def test_acepta_respuesta_sin_bloque(self):
        assert extract_code("x = 1") == "x = 1"


class TestReintentos:
    def test_reintenta_y_acaba_aceptando(self, idea, ohlcv):
        llm = LLMFalso(SIN_INDICATORS, BUENO)
        r = run_coder(idea, llm, ohlcv)
        assert r.ok
        assert r.retry_count == 1
        assert len(llm.prompts) == 2

    def test_reinyecta_los_problemas_en_el_siguiente_prompt(self, idea, ohlcv):
        """Para que el modelo pueda corregirlos, en vez de repetir el error."""
        llm = LLMFalso(SIN_INDICATORS, BUENO)
        run_coder(idea, llm, ohlcv)
        assert "El intento anterior falló por" in llm.prompts[1]
        assert "indicators" in llm.prompts[1]

    def test_se_rinde_tras_el_maximo_de_intentos(self, idea, ohlcv):
        llm = LLMFalso(SIN_INDICATORS)
        r = run_coder(idea, llm, ohlcv)
        assert not r.ok
        assert len(r.attempts) == MAX_RETRIES
        assert r.failure_reason

    def test_conserva_el_historial_de_intentos(self, idea, ohlcv):
        r = run_coder(idea, LLMFalso(SIN_INDICATORS, NUNCA_DISPARA, BUENO), ohlcv)
        assert r.ok
        assert len(r.attempts) == 3
        assert not r.attempts[0].ok and not r.attempts[1].ok and r.attempts[2].ok


class TestGateDeLookahead:
    def test_rechaza_codigo_que_mira_el_futuro(self, idea, ohlcv):
        """Corre ANTES del Optimizer: mata barato y ahorra 25 ensayos."""
        r = run_coder(idea, LLMFalso(CON_FUGA), ohlcv)
        assert not r.ok
        assert "datos futuros" in r.failure_reason

    def test_le_dice_al_modelo_en_que_columna_esta_la_fuga(self, idea, ohlcv):
        llm = LLMFalso(CON_FUGA)
        run_coder(idea, llm, ohlcv)
        assert "datos futuros" in llm.prompts[1]


class TestSmokeTest:
    def test_rechaza_una_señal_que_nunca_dispara(self, idea, ohlcv):
        r = run_coder(idea, LLMFalso(NUNCA_DISPARA), ohlcv)
        assert not r.ok
        assert "no dispara nunca" in r.failure_reason


class TestPromptNeutral:
    """decisions/0004: el prompt es idéntico para los cuatro equipos. Si
    llevara ingeniería afinada contra un modelo, sesgaría el experimento."""

    def test_no_menciona_ningun_modelo(self, idea):
        prompt = build_prompt(idea).lower()
        for modelo in ("claude", "gpt", "kimi", "anthropic", "openai"):
            assert modelo not in prompt

    def test_incluye_la_idea_completa(self, idea):
        prompt = build_prompt(idea)
        assert idea.name in prompt
        assert idea.entry_condition in prompt
        assert idea.exit_condition in prompt

    def test_declara_el_contrato_y_las_prohibiciones(self, idea):
        prompt = build_prompt(idea)
        assert "PARAM_SPACE" in prompt
        assert "indicators" in prompt
        assert "generate_signals" in prompt
        for prohibido in ("shift(-n)", "center=True", "bfill()", "interpolate()"):
            assert prohibido in prompt


class TestBloqueDeStop:
    def test_el_prompt_pide_el_stop_en_el_brazo(self, idea):
        from team_agent.agents.coder import build_prompt

        p = build_prompt(idea, exige_stop=True)
        assert "STOP_SPACE" in p
        assert "stop_atr" in p
        assert "3.0" in p

    def test_el_prompt_por_defecto_no_menciona_el_stop(self, idea):
        """El brazo de referencia tiene que recibir el prompt de siempre, o la
        comparación mediría dos prompts distintos además de dos motores."""
        from team_agent.agents.coder import build_prompt

        p = build_prompt(idea)
        assert "STOP_SPACE" not in p
        assert "stop_atr" not in p

    def test_avisa_que_el_stop_no_va_en_param_space(self, idea):
        """Es el error que el modelo va a cometer por defecto."""
        from team_agent.agents.coder import build_prompt

        p = build_prompt(idea, exige_stop=True)
        assert "PARAM_SPACE" in p


# Un PARAM_SPACE disjunto de los hints y otro que sí los cubre, sobre la misma
# estrategia, para poder guionizar el reintento.
DISJUNTO = '''```python
import pandas as pd

PARAM_SPACE = {"n_tend": (5, 30, "int")}


def indicators(df, n_tend):
    media = df["close"].rolling(n_tend).mean()
    return pd.DataFrame({"media": media, "distancia": df["close"] - media})


def generate_signals(df, n_tend):
    ind = indicators(df, n_tend)
    return (ind["distancia"] < 0).fillna(False), (ind["distancia"] > 0).fillna(False)
```'''

CUBRE = DISJUNTO.replace('(5, 30, "int")', '(40, 250, "int")')


@pytest.fixture
def idea_con_hints():
    return StrategyIdea(
        name="Tendencia lenta", source="self-generated", type="momentum",
        rationale="la tendencia larga persiste", entry_condition="precio sobre la media",
        exit_condition="precio bajo la media", instruments=["xauusd"], timeframe="1h",
        risk_profile="moderate", regime_fit=["bull"],
        param_hints={"n_tend": [72, 120, 200]})


class TestElCoderVeYRespetaLosHints:
    def test_el_prompt_lleva_los_hints(self, idea_con_hints):
        prompt = build_prompt(idea_con_hints)
        assert "n_tend" in prompt
        assert "72" in prompt and "200" in prompt
        assert "no podés estrecharlo" in prompt or "no puedes estrecharlo" in prompt

    def test_sin_hints_el_prompt_dice_ninguno(self, idea):
        assert "Parámetros sugeridos: ninguno" in build_prompt(idea)

    def test_reinyecta_la_cobertura_de_hints(self, idea_con_hints, ohlcv):
        llm = LLMFalso(DISJUNTO, CUBRE)
        r = run_coder(idea_con_hints, llm, ohlcv)
        assert r.ok
        assert r.retry_count == 1
        assert "no cubre" in llm.prompts[1]
        assert r.param_space == {"n_tend": (40, 250, "int")}

    def test_un_rango_que_cubre_pasa_al_primer_intento(self, idea_con_hints, ohlcv):
        llm = LLMFalso(CUBRE)
        r = run_coder(idea_con_hints, llm, ohlcv)
        assert r.ok and r.retry_count == 0

    def test_sin_hints_un_rango_cualquiera_sigue_valiendo(self, idea, ohlcv):
        """La condición de referencia: las ideas sin hints no cambian."""
        r = run_coder(idea, LLMFalso(BUENO), ohlcv)
        assert r.ok and r.retry_count == 0
