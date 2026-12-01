"""Tests del gate de evidencia (decisions/0013).

Los conteos usados son los medidos en la auditoría sobre 2018+ con split 50/50,
de modo que los tests fallen si alguien mueve un piso a un lado u otro de la
evidencia real.
"""

import pytest

from team_agent.config.gates import (
    ALL_TIMEFRAMES,
    HIGH_TIMEFRAMES,
    has_sufficient_evidence,
    min_trades,
)


class TestMinTrades:
    def test_el_piso_es_el_mismo_en_todos_los_timeframes(self):
        """decisions/0027: 50 en todas partes, sin régimen diferencial."""
        assert {min_trades(tf) for tf in ALL_TIMEFRAMES} == {50}

    def test_no_hay_confound_por_timeframe(self):
        """Un piso igual elimina la asimetría que decisions/0012 introducía."""
        for tf in HIGH_TIMEFRAMES:
            assert min_trades(tf) == min_trades("1h")

    def test_rechaza_timeframe_no_soportado(self):
        with pytest.raises(ValueError):
            min_trades("1d")

    def test_cubre_todos_los_timeframes_declarados(self):
        for tf in ALL_TIMEFRAMES:
            assert min_trades(tf) > 0


class TestEvidencia:
    def test_acepta_la_estrategia_mediana_en_4h(self):
        """Mediana medida en 4h: 71 IS / 73 OOS."""
        assert has_sufficient_evidence("4h", 71, 73)

    def test_rechaza_la_estrategia_mas_debil_en_4h(self):
        """Peor estrategia medida en 4h: 24 IS / 26 OOS."""
        assert not has_sufficient_evidence("4h", 24, 26)

    def test_acepta_la_mediana_en_1h(self):
        assert has_sufficient_evidence("1h", 280, 275)

    def test_acepta_el_caso_del_piloto(self):
        """112 IS / 96 OOS: rechazada con el piso anterior de 100, aceptada
        ahora (decisions/0027)."""
        assert has_sufficient_evidence("1h", 112, 96)

    def test_exige_el_piso_en_ambos_tramos(self):
        """Muestra abundante en IS no compensa su ausencia en OOS."""
        assert not has_sufficient_evidence("1h", 1000, 40)
        assert not has_sufficient_evidence("1h", 40, 1000)

    def test_el_limite_exacto_pasa(self):
        assert has_sufficient_evidence("4h", 50, 50)
        assert not has_sufficient_evidence("4h", 49, 50)
