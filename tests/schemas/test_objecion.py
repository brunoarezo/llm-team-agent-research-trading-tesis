"""El contrato de la objeción falsable (decisions/0095).

Lo que estos tests protegen es el compromiso previo: la objeción no vale si no
dice qué número la retiraría. Y que el campo sea opcional, porque en
`una_pasada` no existe y las 49 sesiones ya corridas se leen igual.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from team_agent.backtesting.sondas import SONDAS
from team_agent.schemas.evaluation import ChallengerOutput, ObjecionFalsable


def _challenger(**extra):
    base = dict(
        overfitting_risk="LOW", regime_dependency_risk="HIGH",
        cost_fragility_risk="LOW", concentration_risk="LOW",
        decay_risk="LOW", lookahead_risk="LOW",
        overall_verdict="WEAK_REJECT", key_argument="solo funciona desde 2022",
    )
    base.update(extra)
    return ChallengerOutput(**base)


class TestElCampoEsOpcional:
    def test_sin_objecion_sigue_siendo_valido(self):
        """En `una_pasada` no se pide, y las 49 sesiones ya corridas no la
        tienen. Si fuera obligatoria, no se podrían releer."""
        assert _challenger().objecion is None


class TestLaObjecionExigeCompromisoPrevio:
    def test_una_objecion_completa_se_acepta(self):
        o = ObjecionFalsable(
            eje="regimen", sonda="subperiodo", parametro=3,
            umbral=0.8, direccion="por_encima",
            enunciado="solo funciona en el último tramo alcista")
        assert _challenger(objecion=o).objecion.umbral == 0.8

    def test_una_sonda_fuera_del_catalogo_se_rechaza(self):
        with pytest.raises(ValidationError):
            ObjecionFalsable(
                eje="regimen", sonda="leer_el_futuro", parametro=None,
                umbral=0.8, direccion="por_encima", enunciado="-")

    def test_una_direccion_inventada_se_rechaza(self):
        with pytest.raises(ValidationError):
            ObjecionFalsable(
                eje="regimen", sonda="subperiodo", parametro=3,
                umbral=0.8, direccion="mas_o_menos", enunciado="-")

    def test_sin_umbral_no_hay_objecion(self):
        """Sin el número que la retiraría, la ronda 2 sería retórica."""
        with pytest.raises(ValidationError):
            ObjecionFalsable(
                eje="regimen", sonda="subperiodo", parametro=3,
                direccion="por_encima", enunciado="-")


class TestElCatalogoNoSeBifurca:
    def test_el_schema_y_las_sondas_nombran_lo_mismo(self):
        """Dos listas del mismo catálogo se desincronizan; este test lo caza."""
        from typing import get_args
        from team_agent.schemas.evaluation import NombreSonda
        assert set(get_args(NombreSonda)) == set(SONDAS)
