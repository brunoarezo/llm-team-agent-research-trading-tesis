import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from team_agent.analysis.portfolio import portfolio_actual
from team_agent.persistence.db import init_db


def _serie(base: Path, sid: str, valores) -> str:
    carpeta = base / f"backtests/{sid}"
    carpeta.mkdir(parents=True, exist_ok=True)
    idx = pd.date_range("2022-06-01", periods=len(valores), freq="1h")
    pd.DataFrame({"return": list(valores)}, index=idx).to_parquet(
        carpeta / "outsample_returns.parquet")
    return f"backtests/{sid}/outsample_returns.parquet"


def _alta(conn, sid: str, rel: str | None, estado: str = "ACTIVE") -> None:
    conn.execute(
        "INSERT INTO strategies (id, idea_id, team, session_num, name, symbol,"
        " timeframe, status, code_file, created_at, config_sha)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (sid, f"i{sid}", "kimi", 1, f"Estrategia {sid}", "xauusd", "1h",
         estado, "code.py", "2026-01-01", "sha"))
    if rel:
        conn.execute(
            "INSERT INTO backtest_results (id, strategy_id, phase, period_start,"
            " period_end, sharpe, n_trades, returns_file, config_sha)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (f"b{sid}", sid, "outsample", "2022-06-01", "2022-07-01",
             1.0, 60, rel, "sha"))


@pytest.fixture
def base_con_tres(tmp_path):
    """Dos estrategias gemelas y una independiente.

    HRP tiene que dar a la independiente MÁS peso que a cualquiera de las
    gemelas: repartir por igual entre tres cuando dos son la misma apuesta es
    concentrar sin decirlo, y evitar eso es la razón de usar HRP.
    """
    base = Path(tmp_path)
    conn = init_db(str(base / "experiment.db"))
    rng = np.random.default_rng(7)
    gemela = rng.normal(0, 0.01, 400)
    otra = rng.normal(0, 0.01, 400)

    for sid, vals in (("A", gemela), ("B", gemela * 1.0001), ("C", otra)):
        _alta(conn, sid, _serie(base, sid, vals))
    conn.commit()
    conn.close()
    return base


def test_las_gemelas_pesan_menos_que_la_independiente(base_con_tres):
    p = portfolio_actual(base_con_tres)
    assert p.pesos["C"] > p.pesos["A"]
    assert p.pesos["C"] > p.pesos["B"]


def test_los_pesos_suman_uno(base_con_tres):
    p = portfolio_actual(base_con_tres)
    assert sum(p.pesos.values()) == pytest.approx(1.0)


def test_trae_las_curvas_de_comparacion(base_con_tres):
    """Sin partes iguales no se puede saber si el HRP aportó algo."""
    p = portfolio_actual(base_con_tres)
    assert len(p.curva) > 0
    assert len(p.curva_iguales) == len(p.curva)
    assert p.id_mejor in {"A", "B", "C"}
    assert len(p.curva_mejor) == len(p.curva)


def test_la_matriz_de_correlacion_es_cuadrada_y_diagonal_uno(base_con_tres):
    p = portfolio_actual(base_con_tres)
    assert list(p.correlaciones.columns) == list(p.correlaciones.index)
    assert p.correlaciones.loc["A", "A"] == pytest.approx(1.0)
    # Las gemelas tienen que salir casi perfectamente correlacionadas: si no,
    # la matriz no está midiendo lo que dice medir.
    assert p.correlaciones.loc["A", "B"] > 0.99


def test_una_estrategia_corta_queda_excluida_con_su_motivo(base_con_tres):
    """Sin el bloque de excluidas el reparto parece completo cuando no lo es."""
    rel = _serie(base_con_tres, "D", [0.01] * 5)
    with sqlite3.connect(base_con_tres / "experiment.db") as c:
        _alta(c, "D", rel)
    p = portfolio_actual(base_con_tres)
    assert "D" in p.excluidas
    assert "observaciones" in p.excluidas["D"]
    assert "D" not in p.pesos


def test_una_aprobada_sin_parquet_se_dice_y_no_se_calla(base_con_tres):
    with sqlite3.connect(base_con_tres / "experiment.db") as c:
        _alta(c, "E", None)
    p = portfolio_actual(base_con_tres)
    assert "E" in p.excluidas
    assert "parquet" in p.excluidas["E"]


def test_una_vetada_no_entra_al_reparto(base_con_tres):
    with sqlite3.connect(base_con_tres / "experiment.db") as c:
        c.execute("UPDATE strategies SET status='VETOED' WHERE id='A'")
    p = portfolio_actual(base_con_tres)
    assert "A" not in p.pesos


def test_informa_el_minimo_que_pide_la_sesion(base_con_tres):
    """La UI necesita poder decir 'hay 2, la sesión pide 3'."""
    from team_agent.config.settings import PORTFOLIO_MIN_ESTRATEGIAS
    p = portfolio_actual(base_con_tres)
    assert p.minimo_de_sesion == PORTFOLIO_MIN_ESTRATEGIAS


def test_sin_aprobadas_no_revienta(tmp_path):
    init_db(str(tmp_path / "experiment.db")).close()
    p = portfolio_actual(tmp_path)
    assert p.pesos == {} and p.n_estrategias == 0
