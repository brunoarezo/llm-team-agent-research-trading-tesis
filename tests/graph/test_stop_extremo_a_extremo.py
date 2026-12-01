"""El brazo de stop, de punta a punta, sin tocar la base del experimento.

`tests/config/test_stops.py` ya cubre `validar` en aislamiento; lo que falta
—y lo que este archivo existe para cubrir— es que `session.py` la use de
verdad: que `_process_idea` calcule `exige_stop = pide_stop(modo_stop) and
not par` y lo enhebre hasta `compile_strategy`. Sin `TestElModoDeStopLlegaAlContrato`
esa línea podía romperse sin que ningún test rojo lo dijera (ronda de arreglo 1).
"""
from __future__ import annotations

import pytest

from team_agent.data.provider import SplitProvider
from team_agent.graph import session as ses
from team_agent.schemas.strategy import StrategyIdea
from tests.graph.test_debate_en_sesion import _clientes, _memoria, _LLMPorRol


class TestElStopViajaHastaLaEstrategia:
    def test_una_idea_de_par_no_lleva_stop(self):
        """Los pares quedan fuera de esta versión (decisions/0117): un stop
        sobre un spread de dos patas necesita su propio diseño.

        Esto prueba `compile_strategy` en aislamiento, con el mismo
        `exige_stop=False` que `_process_idea` le pasa a un par (ver
        `TestElModoDeStopLlegaAlContrato` más abajo para la prueba de que
        `session.py` de verdad calcula ese `False`)."""
        from team_agent.agents.code_contract import compile_strategy
        # Un código de par sin STOP_SPACE debe compilar con exige_stop=False,
        # que es como session.py llama a un par aunque el brazo esté activo.
        codigo_par = '''
import pandas as pd

PARAM_SPACE = {"ventana": (10, 50, "int")}


def indicators(df_a, df_b, ventana):
    spread = df_a["close"] - df_b["close"]
    return pd.DataFrame({"spread": spread})


def generate_signals(df_a, df_b, ventana):
    s = indicators(df_a, df_b, ventana)["spread"]
    m = s.rolling(ventana).mean()
    largo = (s < m).fillna(False)
    corto = (s > m).fillna(False)
    vacio = pd.Series(False, index=s.index)
    return largo, vacio, corto, vacio
'''
        m = compile_strategy(codigo_par, es_par=True, exige_stop=False)
        assert m.stop_space is None


# --------------------------------------------------------------------------
# `exige_stop` de verdad enhebrado por `session.py`, no leído de memoria.
#
# `_process_idea` llama a `compile_strategy` con el `exige_stop` que calculó a
# partir de `modo_stop` y de si la idea es par. Se corta la ejecución ahí
# mismo, con un espía que reemplaza `compile_strategy` DENTRO del módulo
# `session`: alcanza con ver el valor que llegó, no hace falta correr el
# optimizador, los gates ni el debate para verificar el enhebrado.
# --------------------------------------------------------------------------

class _CorteEspia(Exception):
    """Señal de "ya vi lo que necesitaba": corta `_process_idea` apenas
    `compile_strategy` recibe la llamada, antes de que haga falta ninguna otra
    pieza del pipeline (optimizer, gates, debate)."""


def _espia_exige_stop(monkeypatch, capturado: dict) -> None:
    def espia(source, es_par=False, exige_stop=False):
        capturado["exige_stop"] = exige_stop
        capturado["es_par"] = es_par
        raise _CorteEspia
    monkeypatch.setattr(ses, "compile_strategy", espia)


IDEA_UN_INSTRUMENTO = {
    "name": "Reversión simple", "source": "self-generated",
    "type": "mean_reversion", "rationale": "vuelve a la media",
    "entry_condition": "precio bajo la media",
    "exit_condition": "precio sobre la media",
    "instruments": ["xauusd"], "timeframe": "1h", "risk_profile": "moderate",
    "regime_fit": ["sideways"], "param_hints": {},
}

# Igual que `CODIGO` de `test_debate_en_sesion`, con `STOP_SPACE` agregado:
# con `modo_stop="declarado"` el Coder recibe `exige_stop=True`, y su propio
# `compile_strategy` (el de `coder.py`, no el espiado) exige declararlo de
# verdad para que `run_coder` llegue a devolver código válido.
CODIGO_CON_STOP = """```python
import pandas as pd

PARAM_SPACE = {"periodo": (5, 30, "int")}
STOP_SPACE = {"stop_atr": (1.0, 3.0, "float")}


def indicators(df, periodo):
    media = df["close"].rolling(periodo).mean()
    return pd.DataFrame({"media": media, "distancia": df["close"] - media})


def generate_signals(df, periodo):
    ind = indicators(df, periodo)
    return (ind["distancia"] < 0).fillna(False), (ind["distancia"] > 0).fillna(False)
```"""


IDEA_PAR = {
    "name": "Reversión del ratio oro/plata", "source": "self-generated",
    "type": "pares", "rationale": "dos metales preciosos comparten factor común",
    "entry_condition": "el ratio se aleja de su media",
    "exit_condition": "el ratio vuelve a su media",
    "instruments": ["xauusd", "xagusd"], "timeframe": "4h",
    "risk_profile": "moderate", "regime_fit": ["sideways"], "param_hints": {},
}

# El mismo código de `tests/graph/test_par_extremo_a_extremo.py`, ya validado
# contra datos reales de este par: sin `STOP_SPACE`, porque un par nunca lo
# necesita (`exige_stop` le llega en `False` incluso con el brazo activo).
REVERSION_DE_SPREAD = '''```python
import pandas as pd

PARAM_SPACE = {"ventana": (50, 300, "int"), "umbral_z": (1.0, 3.0, "float")}


def indicators(df_a, df_b, ventana, umbral_z):
    spread = df_a["close"] / df_b["close"]
    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    return pd.DataFrame({"ratio": spread, "z": (spread - media) / desv})


def generate_signals(df_a, df_b, ventana, umbral_z):
    z = indicators(df_a, df_b, ventana, umbral_z)["z"]
    salida = (z.abs() < 0.5).fillna(False)
    return ((z < -umbral_z).fillna(False), salida,
            (z > umbral_z).fillna(False), salida)
```'''


class TestElModoDeStopLlegaAlContrato:
    """El corazón de la Tarea 9, ejercitado sobre `session.py` de verdad."""

    def test_una_idea_de_un_instrumento_llega_con_exige_stop(self, monkeypatch):
        from tests.graph.test_debate_en_sesion import _Proveedor

        capturado: dict = {}
        _espia_exige_stop(monkeypatch, capturado)
        llm = _LLMPorRol({"coder": CODIGO_CON_STOP})

        with pytest.raises(_CorteEspia):
            ses._process_idea(
                StrategyIdea(**IDEA_UN_INSTRUMENTO), _Proveedor(),
                _clientes(llm), _memoria(), 1, modo_stop="declarado")

        assert capturado["exige_stop"] is True
        assert capturado["es_par"] is False

    def test_un_par_no_lleva_stop_aunque_el_brazo_este_activo(self, monkeypatch):
        """La regla de exclusión de pares (decisions/0117). Antes de este
        test, nada que tocara `session.py` la comprobaba."""
        capturado: dict = {}
        _espia_exige_stop(monkeypatch, capturado)
        llm = _LLMPorRol({"coder": REVERSION_DE_SPREAD})

        with pytest.raises(_CorteEspia):
            ses._process_idea(
                StrategyIdea(**IDEA_PAR), SplitProvider(),
                _clientes(llm), _memoria(), 1, modo_stop="declarado")

        assert capturado["exige_stop"] is False
        assert capturado["es_par"] is True

    def test_sin_stop_no_exige_nada_ni_siquiera_a_un_instrumento(self, monkeypatch):
        """El modo por defecto (`sin_stop`) tiene que dejar el prompt y el
        contrato de siempre: es la condición de referencia."""
        from tests.graph.test_debate_en_sesion import CODIGO, _Proveedor

        capturado: dict = {}
        _espia_exige_stop(monkeypatch, capturado)
        llm = _LLMPorRol({"coder": CODIGO})

        with pytest.raises(_CorteEspia):
            ses._process_idea(
                StrategyIdea(**IDEA_UN_INSTRUMENTO), _Proveedor(),
                _clientes(llm), _memoria(), 1, modo_stop="sin_stop")

        assert capturado["exige_stop"] is False


# --------------------------------------------------------------------------
# Tarea 4: `stop_opcional(modo_stop)` de verdad enhebrado hasta `run_optimizer`.
#
# Hasta esta tarea, `declarado_opcional` pasaba por Tasks 1-3 (modo válido,
# eje binario en el optimizador, sidecar que sabe guardar `None`) pero
# `_process_idea` nunca le pasaba `stop_opcional=True` a `run_optimizer`: el
# modo existía y no tenía ningún efecto. El espía corta en `run_optimizer`
# --que corre DESPUÉS de `compile_strategy`--, así que el coder tiene que
# devolver código válido de verdad (`CODIGO_CON_STOP`, `REVERSION_DE_SPREAD`).
# --------------------------------------------------------------------------

def _espia_run_optimizer(monkeypatch, capturado: dict) -> None:
    def espia(*args, **kwargs):
        capturado["stop_opcional"] = kwargs.get("stop_opcional")
        capturado["stop_space"] = kwargs.get("stop_space")
        raise _CorteEspia
    monkeypatch.setattr(ses, "run_optimizer", espia)


class TestStopOpcionalLlegaAlOptimizador:
    """El corazón de la Tarea 4: `run_optimizer` de verdad, no leído de
    memoria (decisions/0119)."""

    def test_declarado_opcional_le_pasa_la_eleccion_al_optimizador(self, monkeypatch):
        from tests.graph.test_debate_en_sesion import _Proveedor

        capturado: dict = {}
        _espia_run_optimizer(monkeypatch, capturado)
        llm = _LLMPorRol({"coder": CODIGO_CON_STOP})

        with pytest.raises(_CorteEspia):
            ses._process_idea(
                StrategyIdea(**IDEA_UN_INSTRUMENTO), _Proveedor(),
                _clientes(llm), _memoria(), 1, modo_stop="declarado_opcional")

        assert capturado["stop_opcional"] is True
        assert capturado["stop_space"] is not None

    def test_declarado_no_deja_elegir(self, monkeypatch):
        """`declarado` sigue siendo obligatorio: sus 54 sesiones corridas no
        pueden cambiar de comportamiento con este plan."""
        from tests.graph.test_debate_en_sesion import _Proveedor

        capturado: dict = {}
        _espia_run_optimizer(monkeypatch, capturado)
        llm = _LLMPorRol({"coder": CODIGO_CON_STOP})

        with pytest.raises(_CorteEspia):
            ses._process_idea(
                StrategyIdea(**IDEA_UN_INSTRUMENTO), _Proveedor(),
                _clientes(llm), _memoria(), 1, modo_stop="declarado")

        assert capturado["stop_opcional"] is False
        assert capturado["stop_space"] is not None

    def test_un_par_no_puede_elegir_aunque_el_brazo_sea_opcional(self, monkeypatch):
        """La exclusión de pares (decisions/0117) no la levanta el modo
        nuevo: sin `stop_space` la pregunta "¿usarlo o no?" no se plantea."""
        capturado: dict = {}
        _espia_run_optimizer(monkeypatch, capturado)
        llm = _LLMPorRol({"coder": REVERSION_DE_SPREAD})

        with pytest.raises(_CorteEspia):
            ses._process_idea(
                StrategyIdea(**IDEA_PAR), SplitProvider(),
                _clientes(llm), _memoria(), 1, modo_stop="declarado_opcional")

        assert capturado["stop_opcional"] is False
        assert capturado["stop_space"] is None
