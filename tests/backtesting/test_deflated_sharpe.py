"""Tests del Deflated Sharpe Ratio y de la partición con embargo.

El caso central es el primero: la MISMA estrategia debe perder confianza a
medida que crece el número de configuraciones probadas. Si el DSR no hiciera
eso, no estaría corrigiendo el sesgo de selección que decisions/0018 identifica
como el error central de esta clase de trabajo.
"""

import math

import numpy as np
import pandas as pd
import pytest

from team_agent.backtesting.deflated_sharpe import (
    PERIODS_PER_YEAR,
    deannualize,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    max_trials_for_history,
    min_backtest_length,
    probabilistic_sharpe_ratio,
)
from team_agent.backtesting.walk_forward import split_is_oos


@pytest.fixture
def retornos_con_edge():
    rng = np.random.default_rng(0)
    return pd.Series(rng.normal(0.0008, 0.01, 1000))


class TestSesgoDeSeleccion:
    def test_la_confianza_cae_al_crecer_los_ensayos(self, retornos_con_edge):
        """Misma estrategia, mismo Sharpe: más búsqueda, menos evidencia."""
        dsr = [deflated_sharpe_ratio(retornos_con_edge, n).deflated for n in (1, 10, 100, 1000)]
        assert dsr == sorted(dsr, reverse=True)
        assert dsr[0] > dsr[-1]

    def test_el_sharpe_observado_no_cambia(self, retornos_con_edge):
        """Lo que cambia es la interpretación, no la medición."""
        a = deflated_sharpe_ratio(retornos_con_edge, 1)
        b = deflated_sharpe_ratio(retornos_con_edge, 1000)
        assert a.sharpe == pytest.approx(b.sharpe)

    def test_el_umbral_por_azar_crece_con_los_ensayos(self):
        umbrales = [expected_max_sharpe(n, sharpe_std=0.1) for n in (2, 10, 100, 1000)]
        assert umbrales == sorted(umbrales)

    def test_sin_ensayos_multiples_no_hay_umbral(self):
        assert expected_max_sharpe(1, sharpe_std=0.1) == 0.0

    def test_una_malla_mas_dispersa_exige_mas(self):
        """Más variabilidad entre ensayos = más margen para el azar."""
        estrecha = expected_max_sharpe(100, sharpe_std=0.05)
        ancha = expected_max_sharpe(100, sharpe_std=0.50)
        assert ancha > estrecha


class TestSharpeProbabilistico:
    def test_un_sharpe_alto_con_muchas_observaciones_da_confianza_alta(self):
        p = probabilistic_sharpe_ratio(sharpe=0.15, n_observations=1000, skew=0.0, kurtosis=3.0)
        assert p > 0.99

    def test_el_mismo_sharpe_con_pocas_observaciones_da_menos(self):
        muchas = probabilistic_sharpe_ratio(0.15, 1000, 0.0, 3.0)
        pocas = probabilistic_sharpe_ratio(0.15, 30, 0.0, 3.0)
        assert pocas < muchas

    def test_la_asimetria_negativa_penaliza(self):
        """Cola izquierda gruesa: el mismo Sharpe es menos fiable."""
        simetrico = probabilistic_sharpe_ratio(0.1, 500, 0.0, 3.0)
        sesgado = probabilistic_sharpe_ratio(0.1, 500, -1.5, 3.0)
        assert sesgado < simetrico

    def test_superar_un_umbral_mas_alto_es_mas_dificil(self):
        contra_cero = probabilistic_sharpe_ratio(0.1, 500, 0.0, 3.0, benchmark_sharpe=0.0)
        contra_alto = probabilistic_sharpe_ratio(0.1, 500, 0.0, 3.0, benchmark_sharpe=0.09)
        assert contra_alto < contra_cero


class TestRobustez:
    def test_rechaza_series_muy_cortas(self):
        with pytest.raises(ValueError, match="al menos 3"):
            deflated_sharpe_ratio(pd.Series([0.1, 0.2]), n_trials=10)

    def test_rechaza_retornos_constantes(self):
        with pytest.raises(ValueError, match="constantes"):
            deflated_sharpe_ratio(pd.Series([0.01] * 100), n_trials=10)

    def test_devuelve_una_probabilidad(self, retornos_con_edge):
        d = deflated_sharpe_ratio(retornos_con_edge, n_trials=100)
        assert 0.0 <= d.deflated <= 1.0


class TestEmbargo:
    @pytest.fixture
    def serie(self):
        n = 1000
        return pd.DataFrame(
            {"close": np.arange(n, dtype=float)},
            index=pd.date_range("2024-01-01", periods=n, freq="1h"),
        )

    def test_no_hay_solapamiento_entre_tramos(self, serie):
        s = split_is_oos(serie, 0.5, embargo_bars=10)
        assert s.in_sample.index[-1] < s.out_of_sample.index[0]

    def test_descarta_exactamente_las_barras_del_embargo(self, serie):
        s = split_is_oos(serie, 0.5, embargo_bars=10)
        assert len(serie) - len(s.in_sample) - len(s.out_of_sample) == 10

    def test_el_embargo_se_descuenta_del_out_of_sample(self, serie):
        """El corte conserva su posición; se sacrifica el inicio de la evaluación."""
        sin_embargo = split_is_oos(serie, 0.5, embargo_bars=0)
        con_embargo = split_is_oos(serie, 0.5, embargo_bars=10)
        assert len(sin_embargo.in_sample) == len(con_embargo.in_sample)
        assert len(con_embargo.out_of_sample) == len(sin_embargo.out_of_sample) - 10

    def test_respeta_la_fraccion_pedida(self, serie):
        s = split_is_oos(serie, 0.5, embargo_bars=0)
        assert len(s.in_sample) == 500

    def test_rechaza_fraccion_invalida(self, serie):
        with pytest.raises(ValueError, match="entre 0 y 1"):
            split_is_oos(serie, 1.5, embargo_bars=0)

    def test_rechaza_embargo_negativo(self, serie):
        with pytest.raises(ValueError, match="negativo"):
            split_is_oos(serie, 0.5, embargo_bars=-5)

    def test_rechaza_serie_demasiado_corta_para_el_embargo(self, serie):
        with pytest.raises(ValueError, match="demasiado corta"):
            split_is_oos(serie.iloc[:20], 0.5, embargo_bars=100)


class TestPresupuestoDeEnsayos:
    """Verificación contra los casos de calibración del propio paper.

    Bailey, Borwein, López de Prado y Zhu (2014) dan dos números concretos: con
    cinco años de datos no deberían probarse más de 45 configuraciones, y con
    dos años no más de siete. Si estos tests fallan, la implementación dejó de
    reproducir la fuente.
    """

    def test_reproduce_el_caso_de_cinco_anos(self):
        assert min_backtest_length(45) == pytest.approx(5.0, abs=0.05)

    def test_reproduce_el_caso_de_dos_anos(self):
        assert min_backtest_length(7) == pytest.approx(2.0, abs=0.1)

    def test_reproduce_el_sharpe_esperado_con_diez_ensayos(self):
        """El paper: con N=10 se espera un Sharpe dentro de muestra de 1,57."""
        assert expected_max_sharpe(10, 1.0) == pytest.approx(1.57, abs=0.01)

    def test_el_inverso_es_coherente_en_ambas_direcciones(self):
        assert max_trials_for_history(5.0) == 45
        assert max_trials_for_history(2.0) == 7

    def test_respeta_la_cota_superior_del_paper(self):
        """El paper da la cota simple E[max_N] < √(2·ln N)."""
        for n in (10, 45, 100, 1000):
            assert expected_max_sharpe(n, 1.0) < math.sqrt(2 * math.log(n))

    def test_mas_ensayos_exigen_mas_historia(self):
        años = [min_backtest_length(n) for n in (7, 20, 45, 100)]
        assert años == sorted(años)

    def test_un_sharpe_objetivo_mas_bajo_exige_mas_historia(self):
        """Afirmar un edge pequeño requiere más evidencia que uno grande."""
        assert min_backtest_length(25, target_sharpe=0.5) > min_backtest_length(25, target_sharpe=1.0)

    def test_nuestra_configuracion_cabe_en_nuestro_in_sample(self):
        """decisions/0019: 25 ensayos sobre 4,2 años de in-sample."""
        from team_agent.config.settings import OPTIMIZER_CONFIG

        assert min_backtest_length(OPTIMIZER_CONFIG["n_trials"]) <= 4.2

    def test_rechaza_un_sharpe_objetivo_no_positivo(self):
        with pytest.raises(ValueError, match="positivo"):
            min_backtest_length(25, target_sharpe=0.0)


class TestEnsayosPenalizados:
    """Los ensayos con pocas operaciones llegan como -inf. `np.std` sobre un
    array con infinitos devuelve NaN, que se propagaba hasta el DSR sin avisar
    y hacía que el gate pasara en silencio."""

    def test_los_infinitos_no_producen_nan(self, retornos_con_edge):
        malla = pd.Series([0.5, 0.8, 1.2, -np.inf, -np.inf, 0.9])
        d = deflated_sharpe_ratio(retornos_con_edge, n_trials=25, trial_sharpes=malla)
        assert not np.isnan(d.deflated)
        assert not np.isnan(d.benchmark_sharpe)

    def test_usa_solo_los_ensayos_finitos(self, retornos_con_edge):
        finitos = pd.Series([0.5, 0.8, 1.2, 0.9])
        con_infinitos = pd.Series([0.5, 0.8, 1.2, 0.9, -np.inf, -np.inf])
        a = deflated_sharpe_ratio(retornos_con_edge, 25, finitos)
        b = deflated_sharpe_ratio(retornos_con_edge, 25, con_infinitos)
        assert a.benchmark_sharpe == pytest.approx(b.benchmark_sharpe)

    def test_una_malla_entera_penalizada_no_rompe(self, retornos_con_edge):
        todos_inf = pd.Series([-np.inf] * 10)
        d = deflated_sharpe_ratio(retornos_con_edge, 25, todos_inf)
        assert not np.isnan(d.deflated)


class TestUnidadesDelSharpe:
    """El DSR compara dos magnitudes que vienen de sitios distintos: el Sharpe
    de la estrategia se calcula por barra a partir de los retornos, y los de la
    tabla de ensayos salen del motor ya anualizados. Mezclarlos no da error:
    da un umbral ~100x alto y un DSR de cero para todo (decisions/0029)."""

    MALLA_ANUALIZADA = pd.Series([0.2, 0.5, 0.9, 1.4, 0.7, 1.1])

    def test_convierte_los_ensayos_anualizados(self, retornos_con_edge):
        sin_convertir = deflated_sharpe_ratio(retornos_con_edge, 25, self.MALLA_ANUALIZADA)
        convertido = deflated_sharpe_ratio(
            retornos_con_edge, 25, self.MALLA_ANUALIZADA, trial_sharpes_timeframe="1h"
        )
        assert convertido.benchmark_sharpe < sin_convertir.benchmark_sharpe

    def test_sin_convertir_el_umbral_es_inalcanzable(self, retornos_con_edge):
        """Es el sintoma que delataba el bug: DSR = 0 para cualquier estrategia."""
        d = deflated_sharpe_ratio(retornos_con_edge, 25, self.MALLA_ANUALIZADA)
        assert d.deflated == pytest.approx(0.0, abs=1e-6)

    def test_convertido_discrimina_segun_el_edge(self):
        rng = np.random.default_rng(1)
        n = 20000
        sin_edge = pd.Series(rng.normal(0.0, 0.001, n))
        con_edge = pd.Series(rng.normal(0.00005, 0.001, n))
        a = deflated_sharpe_ratio(sin_edge, 25, self.MALLA_ANUALIZADA, trial_sharpes_timeframe="1h")
        b = deflated_sharpe_ratio(con_edge, 25, self.MALLA_ANUALIZADA, trial_sharpes_timeframe="1h")
        assert a.deflated < 0.1
        assert b.deflated > 0.9

    def test_el_factor_es_la_raiz_de_las_barras_por_ano(self):
        for tf, barras in PERIODS_PER_YEAR.items():
            assert deannualize(1.0, tf) == pytest.approx(1 / math.sqrt(barras))

    def test_un_timeframe_mas_alto_tiene_menor_factor(self):
        """A menos barras por año, menor diferencia entre anualizado y por barra."""
        assert deannualize(1.0, "4h") > deannualize(1.0, "1h") > deannualize(1.0, "15min")

    def test_rechaza_un_timeframe_desconocido(self):
        with pytest.raises(ValueError, match="no soportado"):
            deannualize(1.0, "1d")
