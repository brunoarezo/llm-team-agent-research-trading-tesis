"""El sidecar `stop.json`: qué distancia de stop, si alguna, usó cada
estrategia en un brazo con stop (decisions/0119).

Es un sidecar y no una columna ni `best_params`: una columna nueva obliga a
migrar el esquema de la fábrica (`apply_schema` aborta con `SchemaDrift`), y
`best_params` lo splatean cuatro consumidores en `generate_signals`, que no
acepta `stop_atr` como parámetro suyo.
"""
import json

from team_agent.persistence.session_io import guardar_stop


def test_guarda_la_distancia_elegida(tmp_path):
    guardar_stop("TEST_eurusd_1h_abc", 2.35, tmp_path)
    d = json.loads((tmp_path / "backtests" / "TEST_eurusd_1h_abc" / "stop.json").read_text())
    assert d["stop_atr"] == 2.35


def test_guarda_null_cuando_no_hubo_stop(tmp_path):
    """Distinguir 'eligió no usar stop' de 'no se registró' es el punto."""
    guardar_stop("TEST_eurusd_1h_abc", None, tmp_path)
    d = json.loads((tmp_path / "backtests" / "TEST_eurusd_1h_abc" / "stop.json").read_text())
    assert d["stop_atr"] is None


def test_devuelve_la_ruta_relativa_al_experiment_dir(tmp_path):
    """Igual que `write_returns`/`write_trades`: relativa, no absoluta, para
    no atar la base a la máquina que la generó."""
    ruta = guardar_stop("TEST_eurusd_1h_abc", 1.5, tmp_path)
    assert ruta == str((tmp_path / "backtests" / "TEST_eurusd_1h_abc" / "stop.json")
                       .relative_to(tmp_path))
