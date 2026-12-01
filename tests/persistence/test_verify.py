"""Tests de la persistencia y de la verificación anti-alucinación.

El caso central: un agente que dice haber escrito y no escribió debe detener la
sesión. Sin esa comprobación, una escritura parcial silenciosa corrompería la
curva de aprendizaje de un equipo sin dejar rastro en los resultados.
"""

import pytest

from team_agent.persistence.db import TABLES, distinct_config_shas, init_db, table_names
from team_agent.persistence.verify import (
    WriteVerificationError,
    assert_ids_exist,
    assert_wrote,
    row_count,
    snapshot,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


@pytest.fixture
def conn(tmp_path):
    c = init_db(tmp_path / "experiment.db")
    yield c
    c.close()


def insertar_idea(conn, idea_id, team="claude", session=1):
    conn.execute(
        "INSERT INTO ideas (id, team, session_num, session_date, title, signature, status)"
        " VALUES (?,?,?,?,?,?,?)",
        (idea_id, team, session, "2026-08-15", f"idea {idea_id}", f"sig-{idea_id}", "PENDING"),
    )
    conn.commit()


def insertar_backtest(conn, bt_id, sha):
    conn.execute(
        "INSERT INTO backtest_results (id, strategy_id, phase, period_start, period_end, config_sha)"
        " VALUES (?,?,?,?,?,?)",
        (bt_id, "s1", "insample", "2018-01-01", "2022-03-04", sha),
    )
    conn.commit()


class TestEsquema:
    def test_crea_todas_las_tablas(self, conn):
        assert set(TABLES).issubset(set(table_names(conn)))

    def test_es_idempotente(self, tmp_path):
        ruta = tmp_path / "e.db"
        init_db(ruta).close()
        c = init_db(ruta)  # no debe fallar al reaplicarse
        assert set(TABLES).issubset(set(table_names(c)))
        c.close()


class TestConteo:
    def test_cuenta_filas(self, conn):
        assert row_count(conn, "ideas") == 0
        insertar_idea(conn, "i1")
        assert row_count(conn, "ideas") == 1

    def test_filtra(self, conn):
        insertar_idea(conn, "i1", team="claude")
        insertar_idea(conn, "i2", team="gpt")
        assert row_count(conn, "ideas", team="claude") == 1

    def test_rechaza_tabla_desconocida(self, conn):
        with pytest.raises(ValueError, match="desconocida"):
            row_count(conn, "no_existe")


class TestVerificacionDeEscritura:
    def test_pasa_cuando_el_agente_escribio_lo_que_dijo(self, conn):
        antes = snapshot(conn, team="claude")
        for i in range(15):
            insertar_idea(conn, f"i{i}")
        assert_wrote(conn, antes, "ideas", 15, team="claude")

    def test_detiene_la_sesion_si_no_escribio_nada(self, conn):
        """El incidente original: reportó 30 ideas y escribió 0."""
        antes = snapshot(conn, team="claude")
        with pytest.raises(WriteVerificationError, match="se esperaban 30"):
            assert_wrote(conn, antes, "ideas", 30, team="claude")

    def test_detecta_una_escritura_parcial(self, conn):
        antes = snapshot(conn, team="claude")
        for i in range(7):
            insertar_idea(conn, f"i{i}")
        with pytest.raises(WriteVerificationError, match="y hay 7"):
            assert_wrote(conn, antes, "ideas", 15, team="claude")

    def test_el_mensaje_explica_por_que_se_detiene(self, conn):
        antes = snapshot(conn, team="claude")
        with pytest.raises(WriteVerificationError) as exc:
            assert_wrote(conn, antes, "ideas", 5, team="claude")
        assert "el archivo es la verdad" in str(exc.value).lower()

    def test_aisla_por_equipo(self, conn):
        """Lo que escribe otro equipo no debe contar como escritura propia."""
        antes = snapshot(conn, team="claude")
        insertar_idea(conn, "i1", team="gpt")
        with pytest.raises(WriteVerificationError):
            assert_wrote(conn, antes, "ideas", 1, team="claude")


class TestIdentificadoresInventados:
    def test_pasa_si_existen(self, conn):
        insertar_idea(conn, "i1")
        assert_ids_exist(conn, "ideas", ["i1"])

    def test_falla_si_el_agente_los_invento(self, conn):
        insertar_idea(conn, "i1")
        with pytest.raises(WriteVerificationError, match="inexistentes"):
            assert_ids_exist(conn, "ideas", ["i1", "i_inventada"])

    def test_lista_vacia_no_falla(self, conn):
        assert_ids_exist(conn, "ideas", [])


class TestHomogeneidadDelExperimento:
    def test_un_solo_hash_si_no_se_toco_la_configuracion(self, conn):
        insertar_backtest(conn, "b1", SHA_A)
        insertar_backtest(conn, "b2", SHA_A)
        assert distinct_config_shas(conn) == [SHA_A]

    def test_delata_una_relajacion_a_mitad_de_experimento(self, conn):
        """Es la comprobación que el repo preview no podía hacer."""
        insertar_backtest(conn, "b1", SHA_A)
        insertar_backtest(conn, "b2", SHA_B)
        assert len(distinct_config_shas(conn)) == 2
