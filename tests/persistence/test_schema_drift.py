"""Una base con esquema anterior no debe pasar por buena.

Caso real: `experiment.db` existía desde una versión previa de `schema.sql` y
le faltaban las seis columnas que añadieron las decisiones 0018 y 0023.
`apply_schema` la daba por buena porque `CREATE TABLE IF NOT EXISTS` **no toca
una tabla que ya existe**, y el fallo solo habría aparecido al insertar el
informe de validación, a mitad de corrida.
"""

from __future__ import annotations

import pytest

from team_agent.persistence.db import SchemaDrift, apply_schema, check_schema, connect, init_db

VIEJAS = ("deflated_sharpe", "n_optimizer_trials", "expected_max_sharpe",
          "challenger_verdict", "risk_manager_consulted", "format_failures",
          # Anadidas por decisions/0039: el contraste con no hacer nada.
          "tiempo_en_mercado", "retorno_referencia", "sharpe_referencia",
          # Anadidas por decisions/0045: la referencia ajustada por exposicion.
          "sharpe_sin_habilidad", "dd_estrategia", "dd_referencia",
          # Anadidas por decisions/0095: el debate arbitrado.
          "debate_mode", "challenger_verdict_r1", "objecion_eje",
          "objecion_sonda", "objecion_parametro", "objecion_umbral",
          "objecion_direccion", "objecion_enunciado", "sonda_valor",
          "sonda_detalle", "objecion_refutada",
          # La duodecima de 0095 (decisions/0096): sin ella, "el adversario
          # sostuvo su objecion pese a su propia prueba" y "la ronda 2 se
          # cayo" son la misma fila.
          "ronda2_dictamino")


def test_una_base_al_dia_no_tiene_deriva(tmp_path):
    assert check_schema(init_db(tmp_path / "e.db")) == {}


def test_una_base_vacia_no_tiene_deriva(tmp_path):
    """Sin tablas no hay nada desfasado: `apply_schema` las creará."""
    assert check_schema(connect(tmp_path / "e.db")) == {}


def _base_desfasada(tmp_path):
    """Reproduce el caso real: la tabla existe sin las columnas nuevas."""
    conn = connect(tmp_path / "e.db")
    conn.executescript("""
        CREATE TABLE validation_reports (
          id TEXT PRIMARY KEY, strategy_id TEXT NOT NULL, created_at TEXT NOT NULL,
          lookahead_columns TEXT, sharpe_at_1x_costs REAL, sharpe_at_1_5x_costs REAL,
          sharpe_at_2x_costs REAL, plateau_width REAL, plateau_neighbor_min REAL,
          wf_profitable_windows INTEGER, wf_total_windows INTEGER, wf_equity_r2 REAL,
          wf_slope_per_trade REAL, monkey_p_value REAL, monkey_n_samples INTEGER,
          monkey_seed INTEGER, pnl_share_by_asset TEXT, pnl_share_by_direction TEXT,
          veto_reasons TEXT, config_sha TEXT NOT NULL);
    """)
    conn.commit()
    return conn


def test_detecta_las_columnas_que_faltan(tmp_path):
    conn = _base_desfasada(tmp_path)
    faltan = check_schema(conn)
    assert set(faltan) == {"validation_reports"}
    assert faltan["validation_reports"] == set(VIEJAS)


def test_apply_schema_aborta_en_vez_de_migrar_en_silencio(tmp_path):
    """Falla en lugar de migrar sola.

    Una migración automática sobre la base de un experimento en curso dejaría
    filas de dos esquemas distintos sin marca de cuál es cuál, que es justo lo
    que `config_sha` intenta evitar (decisions/0017).
    """
    conn = _base_desfasada(tmp_path)
    with pytest.raises(SchemaDrift) as err:
        apply_schema(conn)
    assert "deflated_sharpe" in str(err.value)
    assert "bórrala" in str(err.value), "el error debe decir qué hacer"


def test_se_puede_desactivar_la_comprobacion(tmp_path):
    conn = _base_desfasada(tmp_path)
    apply_schema(conn, strict=False)  # no lanza
    assert check_schema(conn), "sigue desfasada; solo se dejó de comprobar"
