"""La semilla de la mesa v2: arranca sabiendo lo que el control sabía en S0
(decisions/0151)."""
import pytest

from mesa.sembrar import (Semilla, leer_semilla, mapa_de_la_semilla, sembrar,
                          ultima_sesion_v1)
from team_agent.persistence.db import init_db
from team_agent.persistence.team_memory_io import load_team_memory, save_team_memory
from team_agent.schemas.memory import DesignRule, TeamMemory


def _control(tmp_path, sesiones, estrategias=()):
    """Una carpeta del control con su base y su memoria.

    sesiones: [(session_num, memory_mode, terminada)]
    estrategias: [(id, session_num)]
    """
    carpeta = tmp_path / "control"
    carpeta.mkdir()
    conn = init_db(carpeta / "experiment.db")
    for n, modo, terminada in sesiones:
        conn.execute(
            "INSERT INTO sessions (id, team, session_num, started_at, finished_at, memory_mode,"
            " config_sha) VALUES (?,?,?,?,?,?,?)",
            (f"s{n}", "claude-cli", n, "2026-01-01", "2026-01-01" if terminada else None,
             modo, "sha"))
    for sid, n in estrategias:
        symbol, timeframe = sid.split("_")[1:3]
        conn.execute(
            "INSERT INTO strategies (id, idea_id, team, session_num, name, symbol, timeframe,"
            " status, code_file, param_space, best_params, created_at, config_sha)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sid, "i", "claude-cli", n, "n", symbol, timeframe, "VETOED", "f.py", "{}", "{}",
             "2026-01-01", "sha"))
    conn.commit()
    conn.close()
    m = TeamMemory(team_name="claude-cli", total_sessions=len(sesiones))
    m.design_rules.append(DesignRule(kind="sterile", pattern="REGLA-DEL-CONTROL",
                                     scope={"timeframe": "30min"}, session_added=1))
    save_team_memory(m, carpeta)
    return carpeta


class TestUltimaSesionV1:
    def test_ignora_las_v2_y_las_sin_terminar(self, tmp_path):
        import sqlite3

        c = _control(tmp_path, [(1, "completa", True), (2, None, True),
                                (3, "completa", False), (4, "v2", True)])
        conn = sqlite3.connect(c / "experiment.db")
        assert ultima_sesion_v1(conn, "claude-cli") == 2
        conn.close()


class TestSembrar:
    def test_copia_la_memoria_y_fija_s0(self, tmp_path):
        c = _control(tmp_path, [(1, "completa", True), (2, "completa", True)])
        s = sembrar(tmp_path / "mesa", base=(str(c / "experiment.db"), "claude-cli", None),
                    memoria_base_dir=c)
        assert s == Semilla(str((c / "experiment.db").resolve()), "claude-cli", 2)
        m = load_team_memory("claude-mesa", tmp_path / "mesa")
        assert m.team_name == "claude-mesa"
        assert [r.pattern for r in m.design_rules] == ["REGLA-DEL-CONTROL"]
        assert leer_semilla(tmp_path / "mesa") == s

    def test_no_pisa_una_memoria_que_ya_existe(self, tmp_path):
        """Sembrar dos veces borraría lo que la mesa aprendió desde S0."""
        c = _control(tmp_path, [(1, "completa", True)])
        base = (str(c / "experiment.db"), "claude-cli", None)
        primera = sembrar(tmp_path / "mesa", base=base, memoria_base_dir=c)
        m = load_team_memory("claude-mesa", tmp_path / "mesa")
        m.design_rules.append(DesignRule(kind="sterile", pattern="APRENDIDA-EN-LA-MESA",
                                         scope={"timeframe": "4h"}, session_added=2))
        save_team_memory(m, tmp_path / "mesa")
        assert sembrar(tmp_path / "mesa", base=base, memoria_base_dir=c) == primera
        assert "APRENDIDA-EN-LA-MESA" in [
            r.pattern for r in load_team_memory("claude-mesa", tmp_path / "mesa").design_rules]

    def test_una_mesa_con_memoria_y_sin_semilla_devuelve_none(self, tmp_path):
        save_team_memory(TeamMemory(team_name="claude-mesa"), tmp_path / "mesa")
        assert sembrar(tmp_path / "mesa", base=("no-existe.db", "claude-cli", None)) is None

    def test_se_niega_si_el_control_ya_paso_de_s0(self, tmp_path):
        """Su memoria en disco ya no sería la de S0."""
        c = _control(tmp_path, [(1, "completa", True), (2, "completa", True)])
        with pytest.raises(RuntimeError, match="después de S0"):
            sembrar(tmp_path / "mesa", base=(str(c / "experiment.db"), "claude-cli", 1),
                    memoria_base_dir=c)
        assert not (tmp_path / "mesa" / "memory").exists()

    def test_sin_base_del_control_no_siembra(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            sembrar(tmp_path / "mesa", base=(str(tmp_path / "no.db"), "claude-cli", None))

    def test_sin_memoria_del_control_no_siembra(self, tmp_path):
        """Sembrar una memoria vacía sin avisar sería arrancar en cero creyendo
        que se arrancó en S0."""
        c = _control(tmp_path, [(1, "completa", True)])
        (c / "memory" / "team_claude-cli.json").unlink()
        with pytest.raises(FileNotFoundError, match="memoria del control"):
            sembrar(tmp_path / "mesa", base=(str(c / "experiment.db"), "claude-cli", None),
                    memoria_base_dir=c)
        assert not (tmp_path / "mesa" / "memory").exists()

    def test_no_escribe_nada_del_control(self, tmp_path):
        """La base y la memoria del control solo se leen.

        Lo único que puede aparecer son los `-wal`/`-shm` que SQLite crea para
        cualquier lector de una base en modo WAL, también en `mode=ro`; la base
        y la memoria quedan idénticas byte a byte.
        """
        c = _control(tmp_path, [(1, "completa", True)], estrategias=[("TREN_xauusd_4h_a", 1)])
        antes = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in c.rglob("*") if p.is_file()}
        s = sembrar(tmp_path / "mesa", base=(str(c / "experiment.db"), "claude-cli", None),
                    memoria_base_dir=c)
        mapa_de_la_semilla(s)
        despues = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in c.rglob("*") if p.is_file()}
        assert {p: despues[p] for p in antes} == antes
        nuevos = set(despues) - set(antes)
        assert all(p.name.endswith(("-wal", "-shm")) for p in nuevos)
        assert all(despues[p][1] == b"" for p in nuevos if p.name.endswith("-wal"))

    def test_guarda_la_base_del_control_como_ruta_absoluta(self, tmp_path, monkeypatch):
        """Una sesión v2 lanzada desde otro cwd tiene que encontrar la misma base."""
        from pathlib import Path

        c = _control(tmp_path, [(1, "completa", True)])
        monkeypatch.chdir(tmp_path)
        s = sembrar(tmp_path / "mesa", base=("control/experiment.db", "claude-cli", None),
                    memoria_base_dir=c)
        assert Path(s.base_db).is_absolute()
        assert s.base_db == str((tmp_path / "control" / "experiment.db").resolve())
        assert leer_semilla(tmp_path / "mesa").base_db == s.base_db

    def test_se_niega_si_el_control_no_tiene_sesiones_v1_terminadas(self, tmp_path):
        """S0 = 0 no es un punto de partida: no hay nada que el control supiera."""
        c = _control(tmp_path, [(1, "completa", False)])
        with pytest.raises(RuntimeError, match="S0 = 0"):
            sembrar(tmp_path / "mesa", base=(str(c / "experiment.db"), "claude-cli", None),
                    memoria_base_dir=c)
        assert not (tmp_path / "mesa" / "memory").exists()

class TestMapaDeLaSemilla:
    def test_se_corta_en_s0(self, tmp_path):
        """El aporte del control queda congelado en S0 aunque siga corriendo."""
        c = _control(tmp_path, [(1, "completa", True), (2, "v2", True)],
                     estrategias=[("TREN_xauusd_4h_a", 1), ("TREN_xauusd_4h_b", 2)])
        mapa = mapa_de_la_semilla(Semilla(str(c / "experiment.db"), "claude-cli", 1))
        assert [(x.familia, x.timeframe, x.instrumento, x.envios) for x in mapa.celdas] == [
            ("tendencia", "4h", "xauusd", 1)]
