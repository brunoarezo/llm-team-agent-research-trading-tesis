"""Lo que queda escrito del debate (decisions/0095).

De estas columnas salen los tres resultados: la tasa de retractación, la de
falsabilidad, y el efecto sobre la tasa de aprobación. Si no se escriben, el
brazo corre y no se puede analizar.
"""

from __future__ import annotations

import sqlite3


def _columnas(conn, tabla) -> set[str]:
    return {f[1] for f in conn.execute(f"PRAGMA table_info({tabla})")}


class TestElEsquemaGuardaElDebate:
    def test_validation_reports_tiene_las_columnas_del_debate(self, tmp_path):
        from team_agent.persistence.db import init_db
        conn = init_db(tmp_path / "e.db")
        cols = _columnas(conn, "validation_reports")
        for c in ("debate_mode", "challenger_verdict_r1", "objecion_eje",
                  "objecion_sonda", "objecion_parametro", "objecion_umbral",
                  "objecion_direccion", "objecion_enunciado",
                  "sonda_valor", "sonda_detalle", "objecion_refutada"):
            assert c in cols, f"falta {c}"

    def test_la_columna_challenger_verdict_sigue_existiendo(self, tmp_path):
        """Solo comprueba que la columna siga ahí. Que su CONTENIDO siga siendo
        el veredicto FINAL —y no el de la ronda 1, que cambiaría de sentido en
        silencio el análisis de las 49 sesiones ya corridas— lo fija
        `tests/graph/test_debate_en_sesion.py::TestLoQueQuedaEscrito`, que
        escribe una fila de verdad y lee la columna."""
        from team_agent.persistence.db import init_db
        conn = init_db(tmp_path / "e.db")
        assert "challenger_verdict" in _columnas(conn, "validation_reports")

    def test_sessions_guarda_el_brazo(self, tmp_path):
        from team_agent.persistence.db import init_db
        conn = init_db(tmp_path / "e.db")
        assert "debate_mode" in _columnas(conn, "sessions")
