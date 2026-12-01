"""Los modos de debate, que son el eje del brazo de 0095.

El Challenger dispara una vez y nadie le contesta. Estos tests fijan qué modo
abre la segunda ronda y cuál conserva el comportamiento de las 49 sesiones ya
corridas.
"""

from __future__ import annotations

import pytest

from team_agent.config import debate as D


class TestQueHaceCadaModo:
    def test_una_pasada_no_pide_objecion_ni_abre_segunda_ronda(self):
        """Es la condición de referencia: lo ya corrido."""
        assert not D.pide_objecion("una_pasada")
        assert not D.hay_segunda_ronda("una_pasada")

    def test_arbitrado_pide_objecion_y_abre_segunda_ronda(self):
        assert D.pide_objecion("arbitrado")
        assert D.hay_segunda_ronda("arbitrado")


class TestValidacion:
    def test_un_modo_inventado_no_pasa(self):
        with pytest.raises(ValueError):
            D.validar("debate_a_gritos")

    def test_un_modo_declarado_pero_sin_implementar_no_se_puede_correr(self):
        """Dejarlo elegible daría corridas que se creen de un brazo y son de otro."""
        with pytest.raises(NotImplementedError):
            D.validar("replica")

    def test_los_ejecutables_pasan(self):
        for modo in D.MODOS_EJECUTABLES:
            assert D.validar(modo) == modo

    def test_el_modo_por_defecto_es_el_de_lo_ya_corrido(self):
        """Si el defecto cambiara, una corrida sin bandera dejaría de ser
        comparable con las 49 sesiones del piloto."""
        assert D.MODO_POR_DEFECTO == "una_pasada"
