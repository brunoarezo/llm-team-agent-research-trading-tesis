"""La persistencia de sesión escribe lo que dice escribir.

Estos tests existen por una razón concreta: el piloto que produjo la primera
estrategia que superó los gates **no guardó su código**, y se perdió. Un fallo
de escritura que solo aparece a los quince minutos de corrida es caro, así que
se fija aquí en seco.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from team_agent.persistence.db import init_db
from team_agent.persistence.session_io import SessionStore, _symbol_tf
from team_agent.schemas.evaluation import ValidationReport
from team_agent.schemas.strategy import StrategyIdea


@dataclass
class FakeOutcome:
    strategy_id: str
    approved: bool = True
    reason: str | None = None
    n_trades_is: int = 335
    n_trades_oos: int = 349


@dataclass
class FakeBacktest:
    sharpe_ratio: float = 1.28
    sortino_ratio: float = 1.9
    calmar_ratio: float = 0.8
    max_drawdown: float = -0.15
    total_return: float = 0.42
    profit_factor: float = 1.3
    expectancy: float = 0.002
    n_trades: int = 349
    win_rate: float = 0.48
    portfolio: object = None


@dataclass
class FakeSplit:
    in_sample: pd.DataFrame
    out_of_sample: pd.DataFrame


@pytest.fixture
def idea():
    return StrategyIdea(
        name="Donchian en oro", type="breakout",
        rationale="ruptura de canal", source="self-generated",
        entry_condition="cierre sobre el canal alto",
        exit_condition="cierre bajo el canal bajo",
        instruments=["xauusd"], timeframe="1h", risk_profile="moderate",
        regime_fit=["bull"],
        param_hints={"canal_entrada": [20, 31, 55]},
    )


@pytest.fixture
def store(tmp_path):
    conn = init_db(tmp_path / "experiment.db")
    return SessionStore(conn, tmp_path, "kimi", 1, "sha123")


def test_guarda_el_codigo_como_py_ejecutable(store, tmp_path):
    ruta = store.record_code("BREA_xauusd_1h_abcd1234", "def f():\n    return 1\n", valid=True)
    completa = tmp_path / ruta
    assert completa.exists()
    assert completa.suffix == ".py"
    assert "kimi" in ruta, "el código se separa por equipo"
    assert completa.read_text(encoding="utf-8").startswith("def f()")


def test_guarda_tambien_el_codigo_invalido(store, tmp_path):
    """Cómo falla un modelo al escribir código es un dato del experimento."""
    ruta = store.record_code("BREA_xauusd_1h_abcd1234", "def f(:\n", valid=False)
    assert "INVALIDO" in ruta
    assert (tmp_path / ruta).exists()


def test_una_idea_resuelta_deja_fila_en_ideas_y_en_strategies(store, idea):
    outcome = FakeOutcome("BREA_xauusd_1h_abcd1234")
    store.record_outcome(outcome, idea, "code/kimi/x.py", {"canal": [10, 50]}, {"canal": 31})

    fila = store.conn.execute("SELECT * FROM strategies").fetchone()
    assert fila["status"] == "ACTIVE"
    assert fila["symbol"] == "xauusd" and fila["timeframe"] == "1h"
    assert fila["n_trades_is"] == 335 and fila["n_trades_oos"] == 349
    assert fila["config_sha"] == "sha123"
    assert fila["gate_regime"] == "full", "piso uniforme desde decisions/0027"

    idea_fila = store.conn.execute("SELECT * FROM ideas").fetchone()
    assert idea_fila["status"] == "APPROVED"
    assert idea_fila["strategy_id"] == outcome.strategy_id


def test_una_idea_vetada_conserva_su_motivo(store, idea):
    outcome = FakeOutcome("BREA_xauusd_1h_abcd1234", approved=False,
                          reason="Deflated Sharpe 0.73 bajo el umbral")
    store.record_outcome(outcome, idea, "code/kimi/x.py", {}, None)
    fila = store.conn.execute("SELECT * FROM strategies").fetchone()
    assert fila["status"] == "VETOED"
    assert "0.73" in fila["veto_reason"]


def test_los_backtests_escriben_metricas_y_series(store, tmp_path):
    idx = pd.date_range("2018-01-01", periods=100, freq="h")
    split = FakeSplit(pd.DataFrame(index=idx), pd.DataFrame(index=idx + pd.Timedelta("200h")))
    # Sin portfolio, n_trades=0: no hay series que escribir pero sí métricas.
    bt = FakeBacktest(n_trades=0)
    store.record_backtests("BREA_xauusd_1h_abcd1234", split, bt, bt, {"canal": 31})

    filas = store.conn.execute(
        "SELECT phase, sharpe FROM backtest_results ORDER BY phase").fetchall()
    assert [f["phase"] for f in filas] == ["insample", "outsample"]
    assert filas[0]["sharpe"] == pytest.approx(1.28)


def test_profit_factor_infinito_se_guarda_como_nulo(store):
    """SQLite acepta `inf`, pero un PF infinito significa cero pérdidas y no
    es un número sobre el que agregar. Se guarda como NULL."""
    idx = pd.date_range("2018-01-01", periods=10, freq="h")
    split = FakeSplit(pd.DataFrame(index=idx), pd.DataFrame(index=idx))
    bt = FakeBacktest(n_trades=0, profit_factor=float("inf"))
    store.record_backtests("BREA_xauusd_1h_abcd1234", split, bt, bt, {})
    assert store.conn.execute(
        "SELECT profit_factor FROM backtest_results").fetchone()[0] is None


def test_el_informe_de_validacion_conserva_la_semilla_del_monkey(store):
    report = ValidationReport(
        lookahead_columns=[], sharpe_at_1x_costs=1.28, sharpe_at_1_5x_costs=1.1,
        sharpe_at_2x_costs=0.9, plateau_width=0.84, plateau_neighbor_min=0.5,
        wf_profitable_windows=4, wf_total_windows=6, wf_equity_r2=0.8,
        wf_slope_per_trade=0.001, monkey_p_value=0.02, monkey_n_samples=1000,
        deflated_sharpe=0.73, n_optimizer_trials=25,
        expected_max_sharpe_by_chance=0.5,
        pnl_share_by_asset={"xauusd": 1.0}, pnl_share_by_direction={"long": 0.6},
        config_sha="sha123",
    )
    store.record_validation("BREA_xauusd_1h_abcd1234", report, ["dsr"],
                            "NEUTRAL", True, 2, monkey_seed=42)
    fila = store.conn.execute("SELECT * FROM validation_reports").fetchone()
    assert fila["monkey_seed"] == 42, "sin la semilla, re-correr sería selección por remuestreo"
    assert fila["deflated_sharpe"] == pytest.approx(0.73)
    assert fila["format_failures"] == 2


@pytest.mark.parametrize("sid,esperado", [
    ("BREA_xauusd_1h_abcd1234", ("xauusd", "1h")),
    ("MOME_eurusd_15min_ff00", ("eurusd", "15min")),
    ("malformado", ("desconocido", "desconocido")),
])
def test_symbol_tf_se_recupera_del_identificador(sid, esperado):
    assert _symbol_tf(sid) == esperado


class FakePortfolio:
    """Lo mínimo de un Portfolio de VectorBT que `save_backtest` toca."""

    def __init__(self, n: int = 50):
        idx = pd.date_range("2018-01-01", periods=n, freq="h")
        self._r = pd.Series(np.linspace(-0.001, 0.002, n), index=idx)
        self.trades = type("T", (), {"records_readable": pd.DataFrame({"PnL": [1.0] * n})})()

    def returns(self):
        return self._r


def test_las_rutas_de_parquet_se_guardan_relativas_y_se_pueden_releer(store, tmp_path, idea):
    """Ida y vuelta completa: escribir con save_backtest, leer con carga.cargar.

    Existe porque la primera versión guardaba la ruta **con** el prefijo del
    directorio de experimento, y al releerla quedaba `experiment/experiment/...`.
    El test anterior no lo cazó porque escribía las rutas a mano en la base en
    lugar de pasar por `save_backtest`: probaba la lectura contra su propia
    suposición, no contra lo que el escritor produce.
    """
    from team_agent.analysis.carga import cargar

    idx = pd.date_range("2018-01-01", periods=50, freq="h")
    split = FakeSplit(pd.DataFrame(index=idx), pd.DataFrame(index=idx + pd.Timedelta("100h")))
    bt = FakeBacktest(n_trades=50, portfolio=FakePortfolio())
    sid = "BREA_xauusd_1h_abcd1234"

    ruta = store.record_code(sid, "def generate_signals(df):\n    ...\n", valid=True)
    store.record_backtests(sid, split, bt, bt, {"canal": 31})
    store.record_outcome(FakeOutcome(sid), idea, ruta, {}, {"canal": 31})

    guardada = store.conn.execute(
        "SELECT returns_file FROM backtest_results LIMIT 1").fetchone()[0]
    assert not guardada.startswith(("experiment", "/", "C:")), \
        f"la ruta debe ser relativa al directorio de experimento, es {guardada!r}"

    e = cargar(sid, tmp_path)
    assert len(e.dentro.retornos) == 50
    assert len(e.fuera.operaciones) == 50
    assert e.dentro.equity.iloc[-1] > 0


class TestIdeasGuardadasAlNacer:
    """Las ideas se anotan en cuanto existen, no cuando se resuelven.

    En la sesión 8 un 429 tumbó la corrida y se perdieron 17 ideas que habían
    costado 25 minutos y ~40.000 tokens: solo quedó rastro en el log
    (decisions/0047).
    """

    def _ideas(self):
        return [
            StrategyIdea(
                name=f"Idea {i}", source="https://quantpedia.com", type="momentum",
                rationale=f"razon {i}", entry_condition="cruce al alza",
                exit_condition="cruce a la baja", instruments=["xauusd", "xagusd"],
                timeframe="4h", risk_profile="moderate", regime_fit=["bull"],
                param_hints={"periodo": [10, 20]})
            for i in range(3)
        ]

    def test_quedan_registradas_como_pendientes(self, store):
        store.record_ideas(self._ideas(), lambda i: i.name.replace(" ", "_"))
        filas = store.conn.execute(
            "SELECT title, status FROM ideas ORDER BY title").fetchall()
        assert [f["title"] for f in filas] == ["Idea 0", "Idea 1", "Idea 2"]
        assert {f["status"] for f in filas} == {"PENDING"}

    def test_se_guarda_la_idea_ENTERA_no_un_resumen(self, store):
        """Las columnas sueltas perdían instrumentos, timeframe y condiciones."""
        import json

        store.record_ideas(self._ideas(), lambda i: i.name.replace(" ", "_"))
        payload = json.loads(store.conn.execute(
            "SELECT payload FROM ideas WHERE title='Idea 1'").fetchone()[0])

        assert payload["instruments"] == ["xauusd", "xagusd"]
        assert payload["timeframe"] == "4h"
        assert payload["entry_condition"] == "cruce al alza"
        assert payload["param_hints"] == {"periodo": [10, 20]}

    def test_resolver_una_idea_la_actualiza_y_no_la_duplica(self, store, idea):
        firma = lambda i: i.name.replace(" ", "_")
        store.record_ideas([idea], firma)
        outcome = FakeOutcome("BREA_xauusd_1h_abcd1234", approved=True)
        store.record_outcome(outcome, idea, "code/kimi/x.py", {}, {"p": 1})

        filas = store.conn.execute("SELECT status, strategy_id FROM ideas").fetchall()
        assert len(filas) == 1, "la idea se duplicó en vez de actualizarse"
        assert filas[0]["status"] == "APPROVED"
        assert filas[0]["strategy_id"] == outcome.strategy_id

    def test_una_idea_sin_registro_previo_se_inserta_igual(self, store, idea):
        """Una corrida sin `record_ideas` no debe perder el desenlace."""
        outcome = FakeOutcome("BREA_xauusd_1h_abcd1234", approved=False,
                              reason="sin edge")
        store.record_outcome(outcome, idea, "code/kimi/x.py", {}, None)
        fila = store.conn.execute("SELECT status, rejection_reason FROM ideas").fetchone()
        assert fila["status"] == "REJECTED" and fila["rejection_reason"] == "sin edge"

    def test_las_ideas_sobreviven_a_una_caida_posterior(self, store):
        """Lo que esto compra: la sesión siguiente puede retomarlas."""
        store.record_ideas(self._ideas(), lambda i: i.name.replace(" ", "_"))
        pendientes = store.conn.execute(
            "SELECT COUNT(*) FROM ideas WHERE status='PENDING'").fetchone()[0]
        assert pendientes == 3


class TestRejuicioDeUnaEstrategiaYaResuelta:
    """Re-juzgar una estrategia a la que un defecto nuestro le negó el juicio.

    El desenlace se anotaba con un UPDATE que exigía `status='PENDING'`. Al
    re-juzgar, la fila ya está en REJECTED, así que no casaba y se caía al
    INSERT, que choca contra la fila existente (decisions/0055).
    """

    SID = "BREA_xauusd_1h_abcd1234"

    def test_una_vetada_puede_pasar_a_aprobada(self, store, idea):
        store.record_ideas([idea], lambda _: "firma")
        store.record_outcome(FakeOutcome(self.SID, approved=False, reason="cayó en los gates"),
                             idea, "code.py", {}, {"canal": 31})
        store.record_outcome(FakeOutcome(self.SID, approved=True),
                             idea, "code.py", {}, {"canal": 31})

        fila = store.conn.execute(
            "SELECT status, rejection_reason FROM ideas WHERE strategy_id=?",
            (self.SID,)).fetchone()
        assert fila["status"] == "APPROVED"
        assert fila["rejection_reason"] is None
        assert store.conn.execute(
            "SELECT status FROM strategies WHERE id=?", (self.SID,)
        ).fetchone()["status"] == "ACTIVE"

    def test_no_duplica_la_fila_de_la_idea(self, store, idea):
        store.record_ideas([idea], lambda _: "firma")
        store.record_outcome(FakeOutcome(self.SID, approved=False, reason="x"),
                             idea, "code.py", {}, {})
        store.record_outcome(FakeOutcome(self.SID, approved=True), idea, "code.py", {}, {})
        assert store.conn.execute("SELECT COUNT(*) c FROM ideas").fetchone()["c"] == 1


class TestHistorialDelPortfolio:
    """El portfolio se recalcula cada sesión, pero la Team Memory solo guarda
    la foto vigente: sin una fila por sesión no hay trayectoria, y la
    trayectoria es el resultado primario del pre-registro (decisions/0076)."""

    def _resultado(self, pesos, sharpe, dd, retornos=None):
        import numpy as np
        import pandas as pd
        from team_agent.agents.portfolio_creator import PortfolioCreatorOutput
        if retornos is None:
            idx = pd.date_range("2024-01-01", periods=50, freq="h")
            retornos = pd.Series(np.full(50, 0.001), index=idx)
        return PortfolioCreatorOutput(
            pesos=pesos, retornos=retornos, sharpe=sharpe, max_drawdown=dd,
            correlacion_media=0.05, n_estrategias=len(pesos))

    def test_escribe_una_fila_por_sesion(self, store):
        store.guardar_portfolio(self._resultado({"A": 0.6, "B": 0.4}, 2.4, -0.02))
        fila = store.conn.execute(
            "SELECT team, session_num, n_active, portfolio_sharpe, portfolio_max_dd,"
            " config_sha FROM portfolio_sessions").fetchone()
        assert fila[:3] == ("kimi", 1, 2)
        assert fila[3] == pytest.approx(2.4)
        assert fila[4] == pytest.approx(-0.02)
        assert fila[5] == "sha123", "cada fila lleva su hash de configuración"

    def test_guarda_los_pesos_para_saber_por_que_cambio(self, store):
        import json
        store.guardar_portfolio(self._resultado({"A": 0.7, "B": 0.3}, 1.0, -0.1))
        crudo = store.conn.execute("SELECT weights FROM portfolio_sessions").fetchone()[0]
        assert json.loads(crudo) == {"A": 0.7, "B": 0.3}

    def test_dos_sesiones_dejan_dos_filas_y_no_se_pisan(self, tmp_path):
        from team_agent.persistence.db import init_db
        from team_agent.persistence.session_io import SessionStore
        conn = init_db(tmp_path / "experiment.db")
        SessionStore(conn, tmp_path, "kimi", 1, "sha").guardar_portfolio(
            self._resultado({"A": 1.0}, 1.5, -0.05))
        SessionStore(conn, tmp_path, "kimi", 2, "sha").guardar_portfolio(
            self._resultado({"A": 0.5, "B": 0.5}, 2.0, -0.03))
        filas = conn.execute(
            "SELECT session_num, n_active, portfolio_sharpe FROM portfolio_sessions"
            " ORDER BY session_num").fetchall()
        assert [(f[0], f[1]) for f in filas] == [(1, 1), (2, 2)]
        assert filas[1][2] > filas[0][2]

    def test_deja_las_series_del_conjunto_en_parquet(self, store, tmp_path):
        store.guardar_portfolio(self._resultado({"A": 1.0}, 1.0, -0.1))
        ruta = store.conn.execute(
            "SELECT portfolio_returns_file FROM portfolio_sessions").fetchone()[0]
        assert ruta, "sin la serie no se puede recalcular nada a posteriori"
        assert (tmp_path / ruta).exists()

    def test_un_portfolio_sin_serie_no_revienta(self, store):
        import pandas as pd
        vacio = self._resultado({"A": 1.0}, 0.0, 0.0, retornos=pd.Series(dtype=float))
        store.guardar_portfolio(vacio)
        fila = store.conn.execute(
            "SELECT n_active, portfolio_returns_file FROM portfolio_sessions").fetchone()
        assert fila[0] == 1 and fila[1] == ""


class TestSidecarDeEstresDeAjuste:
    """Sin columnas nuevas: `apply_schema` aborta con SchemaDrift en cuanto lo
    declarado no coincide con el disco (mismo patrón que `stop.json`)."""

    def test_guarda_el_sidecar_de_estres_de_ajuste(self, tmp_path):
        import json

        from team_agent.backtesting.estres_ajuste import EstresDeAjuste
        from team_agent.persistence.session_io import guardar_estres_ajuste

        e = EstresDeAjuste(sharpe_costes_x2=-0.31, expectancy_neta_bps=0.8,
                           coste_ida_y_vuelta_bps=1.5,
                           ratio_coste_expectancy=0.65)
        rel = guardar_estres_ajuste("MEAN_xauusd_1h_abc", e, tmp_path)

        assert rel == str(Path("backtests") / "MEAN_xauusd_1h_abc" / "estres_ajuste.json")
        destino = tmp_path / rel
        assert json.loads(destino.read_text(encoding="utf-8")) == {
            "sharpe_costes_x2": -0.31, "expectancy_neta_bps": 0.8,
            "coste_ida_y_vuelta_bps": 1.5, "ratio_coste_expectancy": 0.65}

    def test_los_nones_se_escriben_como_null(self, tmp_path):
        """Distinguir "no se pudo juzgar" de "no se registró nada" es el dato,
        igual que en `guardar_stop`."""
        import json

        from team_agent.backtesting.estres_ajuste import EstresDeAjuste
        from team_agent.persistence.session_io import guardar_estres_ajuste

        e = EstresDeAjuste(None, None, 1.5, None)
        rel = guardar_estres_ajuste("s", e, tmp_path)
        datos = json.loads((tmp_path / rel).read_text(encoding="utf-8"))
        assert datos["sharpe_costes_x2"] is None
        assert datos["coste_ida_y_vuelta_bps"] == 1.5
