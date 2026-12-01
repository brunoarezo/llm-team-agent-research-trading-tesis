"""Un stop que nunca se dispara es decorativo, y hay que cazarlo.

`param_liveness` (decisions/0033) comprueba que un parámetro mueva alguna
SEÑAL. El stop por construcción no mueve ninguna --lo aplica el motor-- así que
necesita su propia comprobación, paralela y con el mismo propósito.
"""
from dataclasses import dataclass

from team_agent.agents.stop_liveness import revisar_stop


@dataclass
class _Falso:
    n_stops: int
    n_trades: int


class TestRevisarStop:
    def test_pasa_si_el_stop_se_disparo(self):
        assert revisar_stop(_Falso(n_stops=4, n_trades=60), 2.0) is None

    def test_falla_si_no_se_disparo_nunca(self):
        problema = revisar_stop(_Falso(n_stops=0, n_trades=60), 2.9)
        assert problema is not None
        assert "2.9" in problema

    def test_no_juzga_una_estrategia_sin_operaciones(self):
        """Sin operaciones no hay evidencia de nada: lo veta el piso, no esto."""
        assert revisar_stop(_Falso(n_stops=0, n_trades=0), 2.0) is None
