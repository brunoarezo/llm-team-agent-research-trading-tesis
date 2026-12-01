"""Tests de la batería de gates.

Cada caso usa una estrategia sintética de propiedad conocida y comprueba que el
gate correspondiente la caza. Son las cuatro pruebas que el plan declaró
innegociables antes de congelar el pre-registro.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from team_agent.backtesting.validation import ValidationInput, run_validation, veto_reasons
from team_agent.config import gates
from team_agent.schemas.evaluation import ValidationReport

N = 800
SYMBOL = "eurusd"
TF = "1h"


@pytest.fixture
def ohlcv():
    x = np.arange(N)
    close = 100 + 8 * np.sin(x / 5) + x * 0.005
    idx = pd.date_range("2024-01-01", periods=N, freq="1h")
    return pd.DataFrame(
        {"open": close, "high": close + 0.4, "low": close - 0.4,
         "close": close, "volume": np.ones(N)},
        index=idx,
    )


def cruce_medias(df, fast=10, slow=40):
    return df.close.rolling(fast).mean() - df.close.rolling(slow).mean()


def mira_el_futuro(df):
    return df.close.shift(-1) - df.close


def señales(df, fast=10, slow=40):
    spread = cruce_medias(df, fast, slow)
    return (spread > 0).fillna(False), (spread <= 0).fillna(False)


@pytest.fixture
def informe_limpio():
    """Informe con los cinco gates en verde; cada test perturba un campo.

    Se construye a mano en lugar de backtestear una estrategia sintética: así
    cada test comprueba un gate y no depende de que la estrategia de prueba
    resulte rentable.
    """
    return ValidationReport(
        lookahead_columns=[],
        sharpe_at_1x_costs=1.5,
        sharpe_at_1_5x_costs=1.2,
        sharpe_at_2x_costs=0.9,
        plateau_width=0.45,
        plateau_neighbor_min=1.1,
        wf_profitable_windows=5,
        wf_total_windows=6,
        wf_equity_r2=0.88,
        wf_slope_per_trade=0.4,
        monkey_p_value=0.01,
        monkey_n_samples=200,
        deflated_sharpe=0.99,
        n_optimizer_trials=100,
        expected_max_sharpe_by_chance=0.05,
        pnl_share_by_asset={SYMBOL: 1.0},
        pnl_share_by_direction={"Long": 1.0},
        config_sha="0" * 64,
    )


@pytest.fixture
def entrada_base(ohlcv):
    e, x = señales(ohlcv)
    return ValidationInput(
        ohlcv=ohlcv, entries=e, exits=x, symbol=SYMBOL, timeframe=TF,
        signal_fn=cruce_medias, n_monkeys=40, monkey_seed=1,
    )


class TestInformeCompleto:
    def test_produce_los_tres_niveles_de_estres_de_costes(self, entrada_base):
        r = run_validation(entrada_base)
        # A mayor coste, menor Sharpe: si no, el multiplicador no se aplicó.
        assert r.sharpe_at_1x_costs >= r.sharpe_at_1_5x_costs >= r.sharpe_at_2x_costs

    def test_estampa_el_hash_de_configuracion(self, entrada_base):
        assert len(run_validation(entrada_base).config_sha) == 64

    def test_incluye_el_monkey_test(self, entrada_base):
        r = run_validation(entrada_base)
        assert 0.0 <= r.monkey_p_value <= 1.0
        assert r.monkey_n_samples == 40

    def test_reparto_de_pnl_por_direccion_suma_uno(self, entrada_base):
        shares = run_validation(entrada_base).pnl_share_by_direction
        assert sum(shares.values()) == pytest.approx(1.0)


class TestGate1Lookahead:
    def test_señal_limpia_no_reporta_nada(self, entrada_base):
        assert run_validation(entrada_base).lookahead_columns == []

    def test_caza_la_señal_que_mira_el_futuro(self, ohlcv):
        e, x = señales(ohlcv)
        inp = ValidationInput(
            ohlcv=ohlcv, entries=e, exits=x, symbol=SYMBOL, timeframe=TF,
            signal_fn=mira_el_futuro, n_monkeys=10,
        )
        r = run_validation(inp)
        assert r.lookahead_columns
        assert any("lookahead" in m for m in veto_reasons(r, TF, 500, 500))


class TestGate2Costes:
    def test_veta_la_estrategia_cuyo_edge_muere_al_doble(self, informe_limpio):
        r = informe_limpio.model_copy(update={"sharpe_at_2x_costs": -0.4})
        assert any("doble de costes" in m for m in veto_reasons(r, TF, 500, 500))

    def test_no_veta_si_el_edge_sobrevive(self, informe_limpio):
        assert not any("doble de costes" in m for m in veto_reasons(informe_limpio, TF, 500, 500))

    def test_un_sharpe_de_cero_no_alcanza(self, informe_limpio):
        """El umbral es estricto: empatar con cero no es sobrevivir."""
        r = informe_limpio.model_copy(update={"sharpe_at_2x_costs": 0.0})
        assert any("doble de costes" in m for m in veto_reasons(r, TF, 500, 500))


class TestGate3Meseta:
    def test_veta_el_optimo_aislado(self, ohlcv):
        e, x = señales(ohlcv)
        trials = pd.DataFrame({"fast": range(30), "metric": [0.2] * 30})
        trials.loc[7, "metric"] = 9.0  # un único punto supera el piso
        inp = ValidationInput(
            ohlcv=ohlcv, entries=e, exits=x, symbol=SYMBOL, timeframe=TF,
            trials=trials, param_cols=["fast"], plateau_floor=1.0, n_monkeys=10,
        )
        r = run_validation(inp)
        assert r.plateau_width == pytest.approx(1 / 30)
        assert any("meseta" in m for m in veto_reasons(r, TF, 500, 500))
        assert r.plateau_width < gates.MIN_PLATEAU_WIDTH

    def test_acepta_una_meseta_ancha(self, ohlcv):
        e, x = señales(ohlcv)
        trials = pd.DataFrame({"fast": range(30), "metric": [1.5] * 30})
        inp = ValidationInput(
            ohlcv=ohlcv, entries=e, exits=x, symbol=SYMBOL, timeframe=TF,
            trials=trials, param_cols=["fast"], plateau_floor=1.0, n_monkeys=10,
        )
        r = run_validation(inp)
        assert r.plateau_width == pytest.approx(1.0)
        assert not any("meseta" in m for m in veto_reasons(r, TF, 500, 500))


class TestPisoDeEvidencia:
    def test_veta_muestra_insuficiente(self, informe_limpio):
        motivos = veto_reasons(informe_limpio, TF, 20, 20)  # por debajo del piso de 50
        assert any("evidencia insuficiente" in m for m in motivos)

    def test_el_piso_es_igual_en_todos_los_timeframes(self, informe_limpio):
        """decisions/0027: sin régimen diferencial, no hay confound por timeframe."""
        assert veto_reasons(informe_limpio, "4h", 50, 50) == []
        assert veto_reasons(informe_limpio, "1h", 50, 50) == []
        assert gates.min_trades("4h") == gates.min_trades("1h")

    def test_exige_el_piso_en_ambos_tramos(self, informe_limpio):
        assert any("evidencia" in m for m in veto_reasons(informe_limpio, TF, 500, 20))

    def test_la_evidencia_se_reporta_por_tramo(self, informe_limpio):
        """Partido en dos para que la mitad de AJUSTE pueda volver al equipo
        sin arrastrar el conteo del tramo de evaluación (decisions/0142)."""
        solo_ajuste = veto_reasons(informe_limpio, TF, 20, 500)
        assert any("evidencia insuficiente en el tramo de ajuste" in m
                   for m in solo_ajuste)
        assert not any("evaluación" in m for m in solo_ajuste)
        assert "20" in " ".join(solo_ajuste) and "500" not in " ".join(solo_ajuste)

        solo_evaluacion = veto_reasons(informe_limpio, TF, 500, 20)
        assert any("evidencia insuficiente en el tramo de evaluación" in m
                   for m in solo_evaluacion)
        assert not any("ajuste" in m for m in solo_evaluacion)

    def test_con_los_dos_tramos_cortos_salen_dos_motivos(self, informe_limpio):
        motivos = [m for m in veto_reasons(informe_limpio, TF, 20, 20)
                   if "evidencia insuficiente" in m]
        assert len(motivos) == 2


class TestGate6SesgoDeSeleccion:
    """decisions/0018: el Sharpe corregido por el número de ensayos."""

    def test_veta_si_no_sobrevive_al_sesgo_de_seleccion(self, informe_limpio):
        r = informe_limpio.model_copy(update={"deflated_sharpe": 0.40})
        motivos = veto_reasons(r, TF, 500, 500)
        assert any("sesgo de selección" in m for m in motivos)

    def test_el_mensaje_dice_cuantos_ensayos_hubo(self, informe_limpio):
        r = informe_limpio.model_copy(update={"deflated_sharpe": 0.40, "n_optimizer_trials": 250})
        assert any("250 ensayos" in m for m in veto_reasons(r, TF, 500, 500))

    def test_no_veta_si_sobrevive(self, informe_limpio):
        assert not any("sesgo" in m for m in veto_reasons(informe_limpio, TF, 500, 500))

    def test_el_informe_real_lo_calcula(self, ohlcv):
        e, x = señales(ohlcv)
        inp = ValidationInput(
            ohlcv=ohlcv, entries=e, exits=x, symbol=SYMBOL, timeframe=TF,
            n_monkeys=10, n_optimizer_trials=100,
        )
        r = run_validation(inp)
        assert r.n_optimizer_trials == 100
        assert r.deflated_sharpe is None or 0.0 <= r.deflated_sharpe <= 1.0

    def test_el_gate_y_el_outcome_usan_la_misma_cuenta(self, ohlcv):
        """`StrategyOutcome.dsr_ajuste` sale de `dsr_del_ajuste`, la misma
        función que juzga el gate: el número que ve el equipo es el que lo
        vetó o lo dejó pasar (decisions/0163)."""
        from team_agent.backtesting.engine import run_backtest
        from team_agent.backtesting.validation import dsr_del_ajuste

        e, x = señales(ohlcv)
        retornos = run_backtest(ohlcv, e, x, SYMBOL, TF).portfolio.returns()
        inp = ValidationInput(
            ohlcv=ohlcv, entries=e, exits=x, symbol=SYMBOL, timeframe=TF,
            n_monkeys=10, n_optimizer_trials=25, retornos_ajuste=retornos,
        )
        r = run_validation(inp)
        propio = dsr_del_ajuste(retornos, 25, None, "metric", TF)
        assert r.deflated_sharpe is not None
        assert propio is not None and propio.deflated == r.deflated_sharpe

    def test_sin_muestra_el_dsr_del_ajuste_es_none(self):
        from team_agent.backtesting.validation import dsr_del_ajuste

        constantes = pd.Series(0.0, index=pd.date_range("2024", periods=50, freq="h"))
        assert dsr_del_ajuste(constantes, 25, None, "metric", TF) is None


class TestCalculoFallido:
    """Un gate cuyo cálculo falla no puede leerse como aprobado."""

    def test_un_dsr_nan_veta_en_vez_de_pasar(self, informe_limpio):
        import math

        r = informe_limpio.model_copy(update={"deflated_sharpe": math.nan})
        motivos = veto_reasons(r, TF, 500, 500)
        assert any("no se pudo calcular" in m for m in motivos)

    def test_sin_dsr_no_inventa_un_veto(self, informe_limpio):
        """None significa que no aplicaba, no que falló."""
        r = informe_limpio.model_copy(update={"deflated_sharpe": None})
        assert not any("sesgo de selección" in m for m in veto_reasons(r, TF, 500, 500))


class TestGate4WalkForward:
    def test_registra_ventanas_rentables_y_r2(self, ohlcv):
        e, x = señales(ohlcv)
        ventanas = [pd.Series([1.0] * 20), pd.Series([-1.0] * 20), pd.Series([2.0] * 20)]
        inp = ValidationInput(
            ohlcv=ohlcv, entries=e, exits=x, symbol=SYMBOL, timeframe=TF,
            wf_window_pnls=ventanas, n_monkeys=10,
        )
        r = run_validation(inp)
        assert r.wf_total_windows == 3
        assert r.wf_profitable_windows == 2
        assert r.wf_equity_r2 is not None

    def test_no_veta_todavia(self, informe_limpio):
        """decisions/0013: los gates 4 y 5 se registran, no vetan aún.

        Un walk-forward pésimo y un p-valor pésimo no producen veto automático;
        alimentan al Challenger y al Risk Manager, que deciden.
        """
        r = informe_limpio.model_copy(update={
            "wf_profitable_windows": 0,
            "wf_total_windows": 6,
            "wf_equity_r2": 0.01,
            "monkey_p_value": 0.99,
        })
        assert veto_reasons(r, TF, 500, 500) == []


class TestElDSRMideElTramoDeAjuste:
    """El DSR corrige el sesgo de SELECCIÓN, así que tiene que mirar el tramo
    donde hubo selección.

    hasta decisions/0052 la mitad probabilística salía de los retornos de
    evaluación mientras el umbral de deflación salía de la dispersión de los
    ensayos, que son del tramo de ajuste. Ninguna prueba fijaba esto, y por eso
    el desajuste sobrevivió doce sesiones siendo el gate que más vetaba.
    """

    def _con_ajuste(self, entrada_base, retornos):
        return replace(entrada_base, retornos_ajuste=retornos,
                       n_optimizer_trials=25)

    def test_sin_los_retornos_de_ajuste_no_se_calcula(self, entrada_base):
        """Prefiere no dar número a dar el de otro tramo."""
        assert run_validation(entrada_base).deflated_sharpe is None

    def test_sigue_a_los_retornos_de_ajuste_y_no_a_los_de_evaluacion(
            self, entrada_base):
        """Dos tramos de ajuste opuestos, el mismo tramo de evaluación: si el
        DSR no se mueve, está midiendo el tramo equivocado."""
        n = 4000
        rng = np.random.default_rng(7)
        ruido = rng.normal(0, 0.01, n)
        fecha = pd.date_range("2018-01-01", periods=n, freq="h")
        bueno = pd.Series(ruido + 0.004, index=fecha)
        malo = pd.Series(ruido - 0.004, index=fecha)

        dsr_bueno = run_validation(
            self._con_ajuste(entrada_base, bueno)).deflated_sharpe
        dsr_malo = run_validation(
            self._con_ajuste(entrada_base, malo)).deflated_sharpe

        assert dsr_bueno > 0.9 and dsr_malo < 0.1

    def test_el_umbral_sube_con_el_numero_de_ensayos(self, entrada_base):
        """Que la deflación siga viva: probar más configuraciones tiene que
        costar confianza, no ser un adorno."""
        n = 4000
        serie = pd.Series(
            np.random.default_rng(3).normal(0.0004, 0.01, n),
            index=pd.date_range("2018-01-01", periods=n, freq="h"))
        ensayos = pd.DataFrame({"metric": np.linspace(-1.0, 1.5, 40)})

        def dsr_con(n_ensayos):
            return run_validation(replace(
                entrada_base, retornos_ajuste=serie, trials=ensayos,
                n_optimizer_trials=n_ensayos)).deflated_sharpe

        assert dsr_con(2) > dsr_con(200)


class TestElStopLlegaALosGates:
    """La estrategia ES el código más su stop (decisions/0117).

    Antes de esto los gates juzgaban la versión SIN stop —el estrés de costes,
    que VETA, el monkey test y el contraste contra no-hacer-nada— y
    `analizar_stop.py` medía después la que SÍ lo tiene: se aprobaba un objeto y
    se medía otro.
    """

    def test_con_stop_none_el_informe_no_se_mueve(self, entrada_base):
        """La condición que hace comparable el brazo de referencia.

        `sin_stop` pasa `stop_atr=None`, y el informe tiene que salir idéntico
        al de antes de que el eje existiera, hasta el último decimal.
        """
        explicito = run_validation(replace(entrada_base, stop_atr=None))
        por_defecto = run_validation(entrada_base)
        assert explicito.model_dump() == por_defecto.model_dump()

    def test_el_stop_cambia_el_informe(self, entrada_base):
        """Si el informe no se moviera, el stop no estaría llegando a nada."""
        con = run_validation(replace(entrada_base, stop_atr=0.5))
        sin = run_validation(entrada_base)
        assert con.model_dump() != sin.model_dump()

    def test_el_estres_de_costes_mide_la_misma_estrategia_que_la_base(
            self, entrada_base):
        """El gate que VETA tiene que ver el stop en sus tres multiplicadores.

        Si solo lo llevara la medida base, el gate compararía dos objetos
        distintos y su veredicto no significaría nada.
        """
        r = run_validation(replace(entrada_base, stop_atr=0.5))
        assert r.sharpe_at_1x_costs >= r.sharpe_at_1_5x_costs >= r.sharpe_at_2x_costs
        sin = run_validation(entrada_base)
        assert r.sharpe_at_1x_costs != sin.sharpe_at_1x_costs
