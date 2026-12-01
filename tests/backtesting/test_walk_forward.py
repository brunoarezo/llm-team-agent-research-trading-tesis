"""Tests de la selección por meseta y de la calidad del walk-forward.

El caso central es el primero: un pico aislado con métrica altísima debe perder
contra una meseta más modesta. Es exactamente el comportamiento que separa
elegir una zona robusta de sobreajustar al ruido de la optimización.
"""

import numpy as np
import pandas as pd
import pytest

from team_agent.backtesting.walk_forward import (
    assess_walk_forward,
    equity_r2,
    plateau_width,
    select_by_plateau,
    slope_per_trade,
)

FLOOR = 1.0


def trials_con_pico_y_meseta():
    """Un pico aislado en period=3 y una meseta ancha entre 10 y 16.

    El pico vale 5.0 y la meseta 1.4-1.6: quedarse con el máximo elegiría el
    pico, que es justo lo que la selección por meseta debe evitar.
    """
    period = list(range(0, 21))
    metric = [0.5] * 21
    metric[3] = 5.0  # pico aislado, rodeado de valores bajo el piso
    for p in range(10, 17):  # meseta
        metric[p] = 1.5
    return pd.DataFrame({"period": period, "metric": metric})


class TestSeleccionPorMeseta:
    def test_prefiere_la_meseta_al_pico_aislado(self):
        elegido = select_by_plateau(trials_con_pico_y_meseta(), ["period"], "metric", FLOOR)
        assert elegido is not None
        assert 10 <= elegido["period"] <= 16, "eligió fuera de la meseta"

    def test_no_elige_el_maximo_absoluto(self):
        elegido = select_by_plateau(trials_con_pico_y_meseta(), ["period"], "metric", FLOOR)
        assert elegido["period"] != 3

    def test_devuelve_none_si_no_hay_meseta(self):
        """Solo el pico aislado supera el piso: no hay zona robusta."""
        t = pd.DataFrame({"period": range(21), "metric": [0.5] * 21})
        t.loc[3, "metric"] = 5.0
        assert select_by_plateau(t, ["period"], "metric", FLOOR) is None

    def test_devuelve_none_con_muy_pocos_ensayos(self):
        t = pd.DataFrame({"period": [1, 2], "metric": [2.0, 2.0]})
        assert select_by_plateau(t, ["period"], "metric", FLOOR) is None

    def test_normaliza_parametros_de_escalas_distintas(self):
        """Sin normalizar, `period` (5-200) aplastaría a `threshold` (0-1)."""
        rng = np.random.default_rng(0)
        n = 60
        t = pd.DataFrame(
            {
                "period": rng.integers(5, 200, n).astype(float),
                "threshold": rng.random(n),
                "metric": np.full(n, 2.0),
            }
        )
        elegido = select_by_plateau(t, ["period", "threshold"], "metric", FLOOR)
        assert set(elegido) == {"period", "threshold"}

    def test_rechaza_columnas_inexistentes(self):
        t = trials_con_pico_y_meseta()
        with pytest.raises(ValueError, match="Faltan columnas"):
            select_by_plateau(t, ["no_existe"], "metric", FLOOR)

    def test_rechaza_lista_de_parametros_vacia(self):
        with pytest.raises(ValueError, match="al menos un parámetro"):
            select_by_plateau(trials_con_pico_y_meseta(), [], "metric", FLOOR)


class TestAnchoDeMeseta:
    def test_mide_la_fraccion_que_supera_el_piso(self):
        t = trials_con_pico_y_meseta()
        # 7 de la meseta + 1 del pico = 8 de 21
        assert plateau_width(t, ["period"], "metric", FLOOR) == pytest.approx(8 / 21)

    def test_es_cero_si_nada_supera_el_piso(self):
        t = pd.DataFrame({"period": range(10), "metric": [0.1] * 10})
        assert plateau_width(t, ["period"], "metric", FLOOR) == 0.0


class TestR2DeEquity:
    def test_ganancia_regular_da_r2_alto(self):
        assert equity_r2(pd.Series([1.0] * 50)) == pytest.approx(1.0)

    def test_curva_escalonada_da_r2_bajo(self):
        """Hockey-stick: todo el resultado sale de una sola operación."""
        hockey = pd.Series([0.0] * 49 + [100.0])
        assert equity_r2(hockey) < 0.5

    def test_distingue_regular_de_escalonada(self):
        regular = pd.Series(np.full(50, 2.0))
        hockey = pd.Series([0.0] * 49 + [100.0])
        assert equity_r2(regular) > equity_r2(hockey)

    def test_serie_muy_corta_devuelve_nan(self):
        assert np.isnan(equity_r2(pd.Series([1.0, 2.0])))

    def test_equity_constante_devuelve_nan(self):
        """Sin variación, la regularidad no está definida."""
        assert np.isnan(equity_r2(pd.Series([0.0] * 20)))


class TestPendientePorOperacion:
    def test_positiva_si_el_edge_gana(self):
        assert slope_per_trade(pd.Series([2.0] * 30)) == pytest.approx(2.0)

    def test_negativa_si_el_edge_pierde(self):
        assert slope_per_trade(pd.Series([-1.5] * 30)) < 0


class TestCalidadWalkForward:
    def test_cuenta_ventanas_rentables(self):
        ventanas = [
            pd.Series([1.0] * 10),
            pd.Series([-1.0] * 10),
            pd.Series([2.0] * 10),
        ]
        q = assess_walk_forward(ventanas)
        assert q.n_windows == 3
        assert q.profitable_windows == 2
        assert q.profitable_fraction == pytest.approx(2 / 3)
        assert q.total_trades == 30

    def test_detecta_el_hockey_stick_repartido_en_ventanas(self):
        """Una sola ventana concentra todo: el R² lo delata."""
        ventanas = [pd.Series([0.0] * 20) for _ in range(5)]
        ventanas[2] = pd.Series([50.0] * 20)
        assert assess_walk_forward(ventanas).equity_r2 < 0.95

    def test_rechaza_lista_vacia(self):
        with pytest.raises(ValueError, match="al menos una"):
            assess_walk_forward([])


class TestPnlPorVentana:
    """Las sub-ventanas se recortan DENTRO del tramo de ajuste: reutilizar las
    del experimento sería contaminar el de evaluación (decisions/0006)."""

    def _records(self, fechas, pnls):
        return pd.DataFrame({"Exit Timestamp": pd.to_datetime(fechas), "PnL": pnls})

    def test_pnl_por_ventana_reparte_por_fecha_de_salida(self):
        from team_agent.backtesting.walk_forward import pnl_por_ventana

        r = self._records(
            ["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01"], [1.0, 2.0, 3.0, 4.0])
        ventanas = pnl_por_ventana(r, 4)
        assert len(ventanas) == 4
        assert [list(v) for v in ventanas] == [[1.0], [2.0], [3.0], [4.0]]

    def test_el_orden_no_depende_del_de_las_filas(self):
        from team_agent.backtesting.walk_forward import pnl_por_ventana

        r = self._records(
            ["2020-10-01", "2020-01-01", "2020-07-01", "2020-04-01"], [4.0, 1.0, 3.0, 2.0])
        assert [list(v) for v in pnl_por_ventana(r, 4)] == [[1.0], [2.0], [3.0], [4.0]]

    def test_una_ventana_sin_operaciones_queda_vacia(self):
        from team_agent.backtesting.walk_forward import pnl_por_ventana

        r = self._records(["2020-01-01", "2020-01-02", "2020-12-31"], [1.0, 1.0, 5.0])
        ventanas = pnl_por_ventana(r, 4)
        assert len(ventanas) == 4
        assert len(ventanas[0]) == 2 and len(ventanas[1]) == 0
        assert list(ventanas[3]) == [5.0]

    def test_todas_las_operaciones_se_reparten_una_sola_vez(self):
        from team_agent.backtesting.walk_forward import pnl_por_ventana

        fechas = pd.date_range("2020-01-01", periods=37, freq="10D")
        r = self._records(fechas, list(range(37)))
        ventanas = pnl_por_ventana(r, 4)
        assert sum(len(v) for v in ventanas) == 37
        assert sorted(v for w in ventanas for v in w) == list(range(37))

    def test_sin_operaciones_devuelve_k_ventanas_vacias(self):
        from team_agent.backtesting.walk_forward import pnl_por_ventana

        vacio = pd.DataFrame({"Exit Timestamp": pd.to_datetime([]), "PnL": []})
        assert [len(v) for v in pnl_por_ventana(vacio, 4)] == [0, 0, 0, 0]

    def test_el_resultado_alimenta_assess_walk_forward(self):
        from team_agent.backtesting.walk_forward import assess_walk_forward, pnl_por_ventana

        fechas = pd.date_range("2020-01-01", periods=40, freq="10D")
        r = self._records(fechas, [1.0] * 40)
        q = assess_walk_forward(pnl_por_ventana(r, 4))
        assert q.n_windows == 4 and q.profitable_windows == 4
        assert q.total_trades == 40
