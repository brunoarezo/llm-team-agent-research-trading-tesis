import json
import sqlite3

import pytest

from mesa.comparar import Comparacion, comparar, sesiones


def _base(ruta, team, filas):
    c = sqlite3.connect(ruta)
    c.executescript("""
        CREATE TABLE sessions (team TEXT, session_num INTEGER, n_ideas_generated INTEGER,
                               n_approved INTEGER, config_sha TEXT, finished_at TEXT);""")
    c.executemany("INSERT INTO sessions VALUES (?,?,?,?,?,?)",
                  [(team, n, ideas, apr, "sha", "x") for n, ideas, apr in filas])
    c.commit(); c.close()


def _base_con_ideas(ruta, team, sesiones_, ideas):
    """sesiones_: [(n, n_ideas, n_apr)]; ideas: [(session_num, status, instrumentos|None)]."""
    c = sqlite3.connect(ruta)
    c.executescript("""
        CREATE TABLE sessions (team TEXT, session_num INTEGER, n_ideas_generated INTEGER,
                               n_approved INTEGER, config_sha TEXT, finished_at TEXT);
        CREATE TABLE ideas (team TEXT, session_num INTEGER, status TEXT, payload TEXT);""")
    c.executemany("INSERT INTO sessions VALUES (?,?,?,?,?,?)",
                  [(team, n, i, a, "sha", "x") for n, i, a in sesiones_])
    c.executemany("INSERT INTO ideas VALUES (?,?,?,?)",
                  [(team, n, st, None if ins is None else json.dumps({"instruments": ins}))
                   for n, st, ins in ideas])
    c.commit(); c.close()


def test_tasas_y_fisher(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    _base(a, "claude-cli", [(1, 20, 0), (2, 20, 1), (3, 20, 1)])
    _base(b, "claude-mesa", [(1, 23, 3), (2, 23, 4)])
    r = comparar(a, b)
    assert isinstance(r, Comparacion)
    assert r.control.ideas == 60 and r.control.aprobadas == 2
    assert r.mesa.ideas == 46 and r.mesa.aprobadas == 7
    assert 0 <= r.fisher_p <= 1 and r.mesa.tasa > r.control.tasa
    # Verify connections are closed: files can be removed without PermissionError
    a.unlink(); b.unlink()


def test_filtra_por_sha(tmp_path):
    a = tmp_path / "a.db"
    _base(a, "claude-cli", [(1, 20, 1)])
    assert sesiones(sqlite3.connect(a), "claude-cli", config_sha="otro") == []
    assert sesiones(sqlite3.connect(a), "claude-cli") == [(1, 20, 1)]


def test_solo_nucleo_ignora_las_ideas_con_algun_instrumento_de_ampliacion(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    _base_con_ideas(a, "claude-cli", [(1, 3, 1)],
                    [(1, "APPROVED", ["eurusd"]), (1, "REJECTED", ["sp500"]), (1, "REJECTED", None)])
    _base_con_ideas(b, "claude-mesa", [(1, 5, 2)],
                    [(1, "APPROVED", ["sp500"]), (1, "REJECTED", ["ndx"]),
                     (1, "APPROVED", ["btcusd"]),            # ampliación: fuera
                     (1, "REJECTED", ["eurusd", "nvda"]),    # un par con una pata de ampliación: fuera
                     (1, "REJECTED", ["gdaxi"])])
    r = comparar(a, b, solo_nucleo=True)
    assert (r.control.ideas, r.control.aprobadas) == (3, 1)   # None cuenta como núcleo
    assert (r.mesa.ideas, r.mesa.aprobadas) == (3, 1)
    assert r.control.sesiones == 1 and r.mesa.sesiones == 1


def test_sin_solo_nucleo_sigue_contando_por_sesion(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    _base_con_ideas(a, "claude-cli", [(1, 3, 1)], [(1, "APPROVED", ["eurusd"])])
    _base_con_ideas(b, "claude-mesa", [(1, 5, 2)], [(1, "APPROVED", ["btcusd"])])
    r = comparar(a, b)
    assert (r.mesa.ideas, r.mesa.aprobadas) == (5, 2)
    a.unlink(); b.unlink()


def _par_de_bases(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    _base_con_ideas(a, "claude-cli", [(1, 1, 1)], [(1, "APPROVED", ["eurusd"])])
    _base_con_ideas(b, "claude-mesa", [(1, 1, 0)], [(1, "REJECTED", ["sp500"])])
    return a, b


def test_main_nombra_la_base_de_conteo_en_cada_modo(tmp_path, capsys):
    from mesa.comparar import main
    a, b = _par_de_bases(tmp_path)
    assert main([str(a), str(b)]) == 0
    por_defecto = capsys.readouterr().out
    assert "base: resumen de sesión (sessions.n_approved)" in por_defecto
    assert "solo núcleo" not in por_defecto
    assert main([str(a), str(b), "--solo-nucleo"]) == 0
    assert "base: ideas (ideas.status), solo núcleo" in capsys.readouterr().out


def test_payload_malformado_o_sin_instruments_cuenta_como_nucleo(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    _base_con_ideas(a, "claude-cli", [(1, 3, 0)],
                    [(1, "REJECTED", ["eurusd"])])
    _base_con_ideas(b, "claude-mesa", [(1, 4, 0)], [(1, "REJECTED", ["btcusd"])])
    for ruta, team, payload in ((a, "claude-cli", "{no es json"), (a, "claude-cli", "[1, 2]"),
                                (a, "claude-cli", json.dumps({"otra": 1}))):
        c = sqlite3.connect(ruta)
        c.execute("INSERT INTO ideas VALUES (?,?,?,?)", (team, 1, "REJECTED", payload))
        c.commit(); c.close()
    r = comparar(a, b, solo_nucleo=True)
    assert r.control.ideas == 4          # la de eurusd y las tres de payload raro
    assert r.mesa.ideas == 0             # btcusd es de la ampliación


def test_una_bandera_desconocida_se_rechaza(tmp_path, capsys):
    from mesa.comparar import main
    a, b = _par_de_bases(tmp_path)
    assert main([str(a), str(b), "--solo-nucleos"]) == 2
    assert "--solo-nucleos" in capsys.readouterr().out


def test_filtra_por_memory_mode_y_null_cuenta_como_completa(tmp_path):
    a = tmp_path / "a.db"
    c = sqlite3.connect(a)
    c.executescript("""
        CREATE TABLE sessions (team TEXT, session_num INTEGER, n_ideas_generated INTEGER,
                               n_approved INTEGER, config_sha TEXT, finished_at TEXT,
                               memory_mode TEXT);""")
    c.executemany("INSERT INTO sessions VALUES (?,?,?,?,?,?,?)", [
        ("claude-cli", 1, 20, 1, "sha", "x", None),
        ("claude-cli", 2, 20, 0, "sha", "x", "completa"),
        ("claude-cli", 3, 20, 2, "sha", "x", "v2")])
    c.commit()
    assert [n for n, _, _ in sesiones(c, "claude-cli", memory_mode="v2")] == [3]
    assert [n for n, _, _ in sesiones(c, "claude-cli", memory_mode="completa")] == [1, 2]
    assert len(sesiones(c, "claude-cli")) == 3
    c.close()


def _base_con_brazos(ruta, team, sesiones_, ideas):
    """sesiones_: [(n, n_ideas, n_apr, memory_mode)]; ideas: [(session_num, status, instrumentos)]."""
    c = sqlite3.connect(ruta)
    c.executescript("""
        CREATE TABLE sessions (team TEXT, session_num INTEGER, n_ideas_generated INTEGER,
                               n_approved INTEGER, config_sha TEXT, finished_at TEXT,
                               memory_mode TEXT);
        CREATE TABLE ideas (team TEXT, session_num INTEGER, status TEXT, payload TEXT);""")
    c.executemany("INSERT INTO sessions VALUES (?,?,?,?,?,?,?)",
                  [(team, n, i, a, "sha", "x", m) for n, i, a, m in sesiones_])
    c.executemany("INSERT INTO ideas VALUES (?,?,?,?)",
                  [(team, n, st, json.dumps({"instruments": ins})) for n, st, ins in ideas])
    c.commit(); c.close()


@pytest.mark.parametrize("solo_nucleo", [False, True])
def test_comparar_filtra_el_brazo_en_los_dos_modos_de_conteo(tmp_path, solo_nucleo):
    """Toda lectura de `sessions` del módulo respeta `memory_mode`, también la
    que hace `_brazo_del_nucleo` antes de contar ideas."""
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    _base_con_brazos(a, "claude-cli", [(1, 1, 1, "completa"), (2, 1, 0, "v2")],
                     [(1, "APPROVED", ["eurusd"]), (2, "REJECTED", ["eurusd"])])
    _base_con_brazos(b, "claude-mesa", [(1, 1, 0, "completa"), (2, 1, 1, "v2")],
                     [(1, "REJECTED", ["sp500"]), (2, "APPROVED", ["sp500"])])
    r = comparar(a, b, solo_nucleo=solo_nucleo, memory_mode="v2")
    assert (r.control.sesiones, r.control.ideas, r.control.aprobadas) == (1, 1, 0)
    assert (r.mesa.sesiones, r.mesa.ideas, r.mesa.aprobadas) == (1, 1, 1)


def _base_con_tokens(ruta, team, filas):
    """filas: [(n, ideas, aprobadas, input_tokens)]."""
    c = sqlite3.connect(ruta)
    c.executescript("""
        CREATE TABLE sessions (team TEXT, session_num INTEGER, n_ideas_generated INTEGER,
                               n_approved INTEGER, config_sha TEXT, finished_at TEXT,
                               input_tokens INTEGER);""")
    c.executemany("INSERT INTO sessions VALUES (?,?,?,?,?,?,?)",
                  [(team, n, i, a, "sha", "x", t) for n, i, a, t in filas])
    c.commit(); c.close()


def test_aprobadas_por_millon_de_tokens(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    _base_con_tokens(a, "claude-cli", [(1, 20, 1, 2_000_000), (2, 20, 1, 2_000_000)])
    _base_con_tokens(b, "claude-mesa", [(1, 23, 3, 6_000_000), (2, 23, 0, None)])
    r = comparar(a, b)
    assert r.control.tokens == 4_000_000 and r.control.aprobadas_por_millon_de_tokens == 0.5
    assert r.mesa.tokens == 6_000_000 and r.mesa.aprobadas_por_millon_de_tokens == 0.5
    a.unlink(); b.unlink()


def test_sin_columna_de_tokens_no_hay_secundaria(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    _base(a, "claude-cli", [(1, 20, 1)])
    _base(b, "claude-mesa", [(1, 23, 1)])
    r = comparar(a, b)
    assert r.control.tokens == 0 and r.control.aprobadas_por_millon_de_tokens is None


def test_main_imprime_la_secundaria_con_su_salvedad(tmp_path, capsys):
    from mesa.comparar import main
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    _base_con_tokens(a, "claude-cli", [(1, 20, 1, 2_000_000)])
    _base_con_tokens(b, "claude-mesa", [(1, 23, 1, None)])
    assert main([str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "secundaria: aprobadas por millón de tokens" in out
    assert "control 0.50" in out and "mesa n/d" in out
    assert "subagentes" in out


def test_tokens_respeta_memory_mode(tmp_path):
    """Mismo filtro que la primaria: en una base con un brazo v2 mezclado con
    sesiones `completa`, los tokens y las aprobadas de `tokens_de`/`comparar`
    cuentan solo las sesiones del brazo pedido."""
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    c = sqlite3.connect(a)
    c.executescript("""
        CREATE TABLE sessions (team TEXT, session_num INTEGER, n_ideas_generated INTEGER,
                               n_approved INTEGER, config_sha TEXT, finished_at TEXT,
                               memory_mode TEXT, input_tokens INTEGER);""")
    c.executemany("INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?)", [
        ("claude-cli", 1, 20, 1, "sha", "x", "completa", 1_000_000),
        ("claude-cli", 2, 20, 1, "sha", "x", "v2", 2_000_000),
        ("claude-cli", 3, 20, 1, "sha", "x", "v2", 2_000_000)])
    c.commit(); c.close()
    d = sqlite3.connect(b)
    d.executescript("""
        CREATE TABLE sessions (team TEXT, session_num INTEGER, n_ideas_generated INTEGER,
                               n_approved INTEGER, config_sha TEXT, finished_at TEXT,
                               memory_mode TEXT, input_tokens INTEGER);""")
    d.execute("INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?)",
              ("claude-mesa", 1, 23, 1, "sha", "x", "v2", 1_000_000))
    d.commit(); d.close()
    r = comparar(a, b, memory_mode="v2")
    assert r.control.sesiones == 2
    assert r.control.tokens == 4_000_000
    assert r.control.aprobadas_por_millon_de_tokens == 0.5
