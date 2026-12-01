"""El Evaluator en la ronda 2 (decisions/0095).

Ve el número nuevo, no la opinión del Challenger. Es lo que mantiene en pie la
independencia que decisions/0023 declaró como el mecanismo.
"""

from __future__ import annotations

from team_agent.agents import evaluator as E
from team_agent.backtesting.sondas import ResultadoSonda
from team_agent.schemas.evaluation import ObjecionFalsable
from tests.agents.test_challenger_debate import _optimizer, _report


class _Backtest:
    sharpe_ratio, sortino_ratio, calmar_ratio = 2.37, 3.1, 2.0
    profit_factor, expectancy, max_drawdown = 1.8, 0.004, -0.082
    win_rate, total_return, n_trades = 0.55, 0.36, 211


def _objecion():
    return ObjecionFalsable(
        eje="regimen", sonda="subperiodo", parametro=3, umbral=0.8,
        direccion="por_encima", enunciado="solo funciona en el tramo alcista")


def _resultado():
    return ResultadoSonda("subperiodo", 3, 1.4,
                          {"tramo_1": 1.4, "tramo_2": 2.0, "tramo_3": 2.9},
                          211, "Sharpe por subperíodo: 1.40, 2.00, 2.90")


class TestElEvaluatorVeElNumeroNoLaOpinion:
    def test_el_prompt_trae_la_medicion(self):
        p = E.build_prompt_ronda2(_optimizer(), _Backtest(), _report(),
                                  _objecion(), _resultado())
        assert "1.40" in p or "1.4" in p

    def test_no_le_dice_que_el_challenger_opina_algo(self):
        """Si le llegara el veredicto adversarial, la segunda lectura dejaría
        de ser independiente (decisions/0023)."""
        p = E.build_prompt_ronda2(_optimizer(), _Backtest(), _report(),
                                  _objecion(), _resultado())
        bajo = p.lower()
        assert "challenger" not in bajo
        assert "adversarial" not in bajo
        for veredicto in ("STRONG_REJECT", "WEAK_REJECT", "SUPPORT", "NEUTRAL"):
            assert veredicto not in p

    def test_conserva_las_metricas_de_la_ronda_1(self):
        p = E.build_prompt_ronda2(_optimizer(), _Backtest(), _report(),
                                  _objecion(), _resultado())
        assert "2.37" in p
