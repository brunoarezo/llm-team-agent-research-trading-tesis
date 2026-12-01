"""Tests del modelo de costes (decisions/0005).

Verifican la aritmética y las relaciones de orden entre clases de activo, que
es lo que un error de tipeo en la tabla rompería sin que nada más lo delate.
"""

import pytest

from team_agent.config.costs import COST_STRESS_MULTIPLIERS, COSTS, cost_for
from team_agent.config.universe import UNIVERSE

AMPLIACION = ["nvda", "aapl", "msft", "tsla", "amzn", "jpm", "qqq",
              "btcusd", "ethusd", "xrpusd", "ltcusd", "solusd", "bnbusd", "adausd",
              "us30", "uk100"]
CRYPTO = ["btcusd", "ethusd", "xrpusd", "ltcusd", "solusd", "bnbusd", "adausd"]
ACCIONES = ["nvda", "aapl", "msft", "tsla", "amzn", "jpm", "qqq"]


class TestAritmetica:
    def test_ida_y_vuelta_es_el_doble_del_lado(self):
        c = cost_for("eurusd")
        assert c.round_trip_bps == pytest.approx(2 * c.per_side_bps)

    def test_lado_suma_horquilla_y_comision(self):
        c = cost_for("eurusd")
        assert c.per_side_bps == pytest.approx(c.spread_bps + c.commission_bps)

    def test_fees_convierte_bps_a_fraccion(self):
        c = cost_for("sp500")
        assert c.fees == pytest.approx(c.per_side_bps / 10_000)

    def test_fees_de_eurusd_en_el_orden_esperado(self):
        """~0,45 bps por lado = 0,000045. Un coste plano de 10 bps sería 0,001."""
        assert cost_for("eurusd").fees == pytest.approx(0.000045, rel=0.01)


class TestCobertura:
    def test_todo_el_universo_tiene_coste(self):
        faltan = [i.symbol for i in UNIVERSE if i.symbol not in COSTS]
        assert not faltan

    def test_la_ampliacion_tiene_coste(self):
        for s in AMPLIACION:
            cost_for(s)  # levanta si falta

    def test_ya_no_hay_costes_de_binance(self):
        assert "btcusdt" not in COSTS and "ethusdt" not in COSTS

    def test_un_activo_desconocido_falla_en_vez_de_costar_cero(self):
        """Silenciar esto regalaría edge a cualquier activo no modelado."""
        with pytest.raises(KeyError):
            cost_for("noexiste")


class TestRelacionesDeOrden:
    def test_fx_major_es_mas_barato_que_cross(self):
        assert cost_for("eurusd").round_trip_bps < cost_for("gbpjpy").round_trip_bps

    def test_oro_es_mas_barato_que_plata(self):
        assert cost_for("xauusd").round_trip_bps < cost_for("xagusd").round_trip_bps

    def test_la_crypto_media_cuesta_mas_que_la_media_de_las_otras_clases(self):
        media = lambda simbolos: sum(cost_for(s).round_trip_bps for s in simbolos) / len(simbolos)
        otras = [s for s in COSTS if s not in CRYPTO]
        assert media(CRYPTO) > media(otras)

    def test_btc_es_la_crypto_mas_barata_y_ada_la_mas_cara(self):
        rt = {s: cost_for(s).round_trip_bps for s in CRYPTO}
        assert min(rt, key=rt.get) == "btcusd" and max(rt, key=rt.get) == "adausd"

    def test_una_accion_grande_cuesta_menos_que_cualquier_crypto(self):
        assert max(cost_for(s).round_trip_bps for s in ACCIONES) < min(
            cost_for(s).round_trip_bps for s in CRYPTO)

    def test_ningun_coste_es_cero_ni_negativo(self):
        for symbol in COSTS:
            assert cost_for(symbol).round_trip_bps > 0


class TestEstresDeCostes:
    def test_incluye_el_nominal_y_llega_al_doble(self):
        assert COST_STRESS_MULTIPLIERS[0] == 1.0
        assert max(COST_STRESS_MULTIPLIERS) == 2.0

    def test_es_creciente(self):
        m = list(COST_STRESS_MULTIPLIERS)
        assert m == sorted(m)


class TestProveniencia:
    def test_ampliacion_tiene_asof_2026_09(self):
        """Los 16 nuevos símbolos deben tener asof 2026-09."""
        for s in AMPLIACION:
            assert cost_for(s).asof == "2026-09"

    def test_simbolos_antiguos_mantienen_asof_2026_08(self):
        """Los símbolos pre-existentes conservan asof 2026-08."""
        antiguos = ["eurusd", "gbpusd", "sp500", "xauusd"]
        for s in antiguos:
            assert cost_for(s).asof == "2026-08"
