"""El contrato de una estrategia de par.

Las dos direcciones son el objeto de un par —largo el spread es comprar A y
vender B—, así que la regla de solo-largo de decisions/0039 se invierte aquí.
Lo que no puede pasar es que las direcciones se contradigan, y eso se comprueba
mecánicamente en vez de pedirlo en el prompt (decisions/0043).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from team_agent.agents.code_contract import compile_strategy, smoke_test_par
from team_agent.agents.coder import build_prompt
from team_agent.schemas.strategy import StrategyIdea

VALIDA = '''import pandas as pd

PARAM_SPACE = {"ventana": (20, 200, "int"), "umbral_z": (1.0, 3.0, "float")}


def indicators(df_a, df_b, ventana, umbral_z):
    spread = df_a["close"] - df_b["close"]
    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    return pd.DataFrame({"spread": spread, "z": (spread - media) / desv})


def generate_signals(df_a, df_b, ventana, umbral_z):
    z = indicators(df_a, df_b, ventana, umbral_z)["z"]
    salida = (z.abs() < 0.5).fillna(False)
    return ((z < -umbral_z).fillna(False), salida,
            (z > umbral_z).fillna(False), salida)
'''

CONTRADICTORIA = VALIDA.replace(
    'return ((z < -umbral_z).fillna(False), salida,\n'
    '            (z > umbral_z).fillna(False), salida)',
    'abre = (z.abs() > umbral_z).fillna(False)\n'
    '    return abre, salida, abre, salida')

DEVUELVE_DOS = VALIDA.replace(
    'return ((z < -umbral_z).fillna(False), salida,\n'
    '            (z > umbral_z).fillna(False), salida)',
    'return (z < -umbral_z).fillna(False), salida')


def marco(n=400, semilla=0, desfase=0.0):
    rng = np.random.default_rng(semilla)
    idx = pd.date_range("2020-01-01", periods=n, freq="h")
    c = pd.Series(100 + desfase + np.cumsum(rng.normal(0, 1, n)), index=idx)
    return pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c,
                         "volume": 1000.0})


@pytest.fixture
def marcos():
    return marco(semilla=1), marco(semilla=2, desfase=3.0)


def idea(instrumentos):
    return StrategyIdea(
        name="x", source="self-generated", type="pares", rationale="r",
        entry_condition="a", exit_condition="b", instruments=instrumentos,
        timeframe="1h", risk_profile="moderate", regime_fit=["sideways"],
        param_hints={})


class TestElPromptSeAdaptaALaIdea:
    def test_una_idea_de_dos_activos_recibe_el_contrato_de_par(self):
        p = build_prompt(idea(["eurusd", "gbpusd"]))
        assert "df_a" in p and "df_b" in p
        assert "entradas_largo" in p and "entradas_corto" in p
        assert "Solo se opera en largo" not in p

    def test_una_idea_de_un_activo_conserva_el_contrato_de_siempre(self):
        p = build_prompt(idea(["xauusd"]))
        assert "df_a" not in p
        assert "Solo se opera en largo" in p

    def test_el_par_avisa_del_nocional_igual(self):
        """Estimar una ratio de cobertura es un ajuste más, con su propio
        riesgo de mirar al futuro: se deja fuera y se dice."""
        p = build_prompt(idea(["xauusd", "xagusd"]))
        assert "NOCIONAL IGUAL" in p
        assert "ratio de" in p and "se descartarían" in p

    def test_el_par_explica_que_las_señales_son_del_spread(self):
        """Si el modelo emitiera señales por pata podría invertir un signo."""
        p = build_prompt(idea(["eurusd", "gbpusd"]))
        assert "DESCRIBEN EL SPREAD" in p


class TestCompilacion:
    def test_compila_una_estrategia_de_par(self):
        m = compile_strategy(VALIDA, es_par=True)
        assert m.es_par
        assert set(m.param_space) == {"ventana", "umbral_z"}

    def test_exige_los_dos_marcos(self):
        """Compilada como par, una función de un solo marco no vale."""
        de_uno = VALIDA.replace("df_a, df_b", "df")
        with pytest.raises(ValueError, match="df_a"):
            compile_strategy(de_uno, es_par=True)

    def test_los_marcos_no_cuentan_como_parametros(self):
        """`df_a` y `df_b` son posicionales, no van en PARAM_SPACE."""
        m = compile_strategy(VALIDA, es_par=True)
        assert "df_a" not in m.param_space


class TestSmokeTestDePar:
    def test_una_estrategia_valida_pasa(self, marcos):
        m = compile_strategy(VALIDA, es_par=True)
        assert smoke_test_par(m, *marcos, {"ventana": 50, "umbral_z": 2.0}) == []

    def test_caza_las_direcciones_contradictorias(self, marcos):
        """Abrir largo y corto en la misma barra abriría y cerraría a la vez."""
        m = compile_strategy(CONTRADICTORIA, es_par=True)
        problemas = smoke_test_par(m, *marcos, {"ventana": 50, "umbral_z": 2.0})
        assert any("largo y en corto a la vez" in p for p in problemas)

    def test_exige_cuatro_series(self, marcos):
        m = compile_strategy(DEVUELVE_DOS, es_par=True)
        problemas = smoke_test_par(m, *marcos, {"ventana": 50, "umbral_z": 2.0})
        assert any("4 Series" in p for p in problemas)

    def test_detecta_una_señal_que_nunca_dispara(self, marcos):
        m = compile_strategy(VALIDA, es_par=True)
        # Un umbral imposible: el z-score nunca lo supera.
        problemas = smoke_test_par(m, *marcos, {"ventana": 50, "umbral_z": 999.0})
        assert any("no dispara nunca" in p for p in problemas)

    def test_informa_si_generate_signals_revienta(self, marcos):
        roto = VALIDA.replace('df_a["close"]', 'df_a["no_existe"]')
        m = compile_strategy(roto, es_par=True)
        problemas = smoke_test_par(m, *marcos, {"ventana": 50, "umbral_z": 2.0})
        assert any("generate_signals falló" in p for p in problemas)


GIRA_DIRECTO = VALIDA.replace(
    '''    salida = (z.abs() < 0.5).fillna(False)
    return ((z < -umbral_z).fillna(False), salida,
            (z > umbral_z).fillna(False), salida)''',
    '''    nunca = pd.Series(False, index=df_a.index)
    return ((z < -umbral_z).fillna(False), nunca,
            (z > umbral_z).fillna(False), nunca)''')


class TestGiroDirecto:
    """Girar de un extremo del spread al otro sin salir por medio.

    Con tamaño porcentual el motor no puede invertir la posición y revienta:
    `SizeType.Percent does not support position reversal`. Se llevó dos ideas
    de una sesión (decisions/0048).

    La red de seguridad cierra en vez de invertir, pero eso **pierde la
    operación del giro en silencio**, que es peor que un error. Por eso se
    comprueba en el contrato.
    """

    def test_se_caza_antes_de_llegar_al_motor(self, marcos):
        m = compile_strategy(GIRA_DIRECTO, es_par=True)
        problemas = smoke_test_par(m, *marcos, {"ventana": 40, "umbral_z": 0.5})
        assert any("gira de una dirección a la otra sin salir" in p
                   for p in problemas)

    def test_el_mensaje_dice_como_arreglarlo(self, marcos):
        m = compile_strategy(GIRA_DIRECTO, es_par=True)
        problemas = smoke_test_par(m, *marcos, {"ventana": 40, "umbral_z": 0.5})
        texto = " ".join(problemas)
        assert "Emite la salida" in texto

    def test_una_estrategia_que_sale_antes_de_girar_pasa(self, marcos):
        """La bien formada atraviesa la zona neutra, donde está su salida."""
        m = compile_strategy(VALIDA, es_par=True)
        assert smoke_test_par(m, *marcos, {"ventana": 50, "umbral_z": 2.0}) == []

    def test_el_motor_no_revienta_aunque_se_cuele(self, marcos):
        """La red de seguridad: mejor perder una operación que la sesión."""
        from team_agent.backtesting.engine import run_pair_backtest

        m = compile_strategy(GIRA_DIRECTO, es_par=True)
        señales = m.generate_signals(*marcos, ventana=40, umbral_z=0.5)
        r = run_pair_backtest(*marcos, *señales, "eurusd", "gbpusd", "1h")
        assert r.n_trades >= 0   # no levanta excepción
