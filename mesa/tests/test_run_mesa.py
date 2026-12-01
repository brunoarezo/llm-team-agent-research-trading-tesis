import sqlite3
from pathlib import Path

import pytest

from mesa.run_mesa import dentro_de_mesa, estado_de_reanudacion, parsear


@pytest.mark.parametrize("ruta, ok", [
    ("mesa/experiment-mesa", True), ("mesa/experiment-mesa-humo", True), ("./mesa/experiment-x", True),
    ("experiment-claude", False), ("experiment-mesa", False), ("../otro", False),
])
def test_solo_escribe_bajo_mesa(ruta, ok):
    assert dentro_de_mesa(ruta) is ok


def test_defaults():
    a = parsear([])
    assert a.presupuesto == 23 and a.experiment_dir == "mesa/experiment-mesa"
    assert a.memoria == "completa" and a.reanudar is None


def test_rechaza_un_directorio_fuera_de_mesa():
    with pytest.raises(SystemExit):
        parsear(["--experiment-dir", "experiment-claude"])


DDL = """
CREATE TABLE sessions (id TEXT PRIMARY KEY, team TEXT, session_num INTEGER,
                       started_at TEXT, finished_at TEXT);
CREATE TABLE mesa_sessions (session_id TEXT PRIMARY KEY, team TEXT, session_num INTEGER);
"""


def _conn():
    c = sqlite3.connect(":memory:")
    c.executescript(DDL)
    return c


class TestEstadoDeReanudacion:
    """`--reanudar N` sobre una sesión ya cerrada la reabriría: el segundo
    tramo escribiría una fila `mesa_sessions` encima de la primera y volvería
    a contar sus envíos. Mejor negarse."""

    def test_sin_fila_es_inexistente(self):
        assert estado_de_reanudacion(_conn(), "claude-mesa", 7) == "inexistente"

    def test_otra_sesion_o_equipo_no_cuenta(self):
        c = _conn()
        c.execute("INSERT INTO sessions VALUES ('id7', 'claude-mesa', 7, 't', NULL)")
        assert estado_de_reanudacion(c, "claude-mesa", 8) == "inexistente"
        assert estado_de_reanudacion(c, "claude-cli", 7) == "inexistente"

    def test_abierta_cuando_no_termino_y_no_hay_fila_de_mesa(self):
        c = _conn()
        c.execute("INSERT INTO sessions VALUES ('id7', 'claude-mesa', 7, 't', NULL)")
        assert estado_de_reanudacion(c, "claude-mesa", 7) == "abierta"

    def test_cerrada_por_finished_at(self):
        c = _conn()
        c.execute("INSERT INTO sessions VALUES ('id7', 'claude-mesa', 7, 't', '2026-09-16')")
        assert estado_de_reanudacion(c, "claude-mesa", 7) == "cerrada"

    def test_cerrada_por_fila_en_mesa_sessions(self):
        c = _conn()
        c.execute("INSERT INTO sessions VALUES ('id7', 'claude-mesa', 7, 't', NULL)")
        c.execute("INSERT INTO mesa_sessions VALUES ('id7', 'claude-mesa', 7)")
        assert estado_de_reanudacion(c, "claude-mesa", 7) == "cerrada"


class TestSemillaDeLaSesion:
    """decisions/0151: el runner siembra antes de cargar la memoria, y solo en
    los brazos que ven el terreno. Todas las rutas son de tmp_path: nada se
    resuelve contra el cwd."""

    def test_un_brazo_sin_terreno_no_siembra_ni_lee_el_control(self, tmp_path):
        from mesa.run_mesa import semilla_de_la_sesion

        assert semilla_de_la_sesion("completa", tmp_path / "mesa",
                                    base=(str(tmp_path / "no.db"), "claude-cli", None),
                                    memoria_base_dir=tmp_path / "nada") is None
        assert not (tmp_path / "mesa").exists()

    def test_v2_siembra_desde_el_control(self, tmp_path):
        from mesa.run_mesa import semilla_de_la_sesion
        from mesa.sembrar import Semilla
        from mesa.tests.test_sembrar import _control

        c = _control(tmp_path, [(1, "completa", True)])
        s = semilla_de_la_sesion("v2", tmp_path / "mesa",
                                 base=(str(c / "experiment.db"), "claude-cli", None),
                                 memoria_base_dir=c)
        assert s == Semilla(str((c / "experiment.db").resolve()), "claude-cli", 1)

    def test_v2_con_memoria_propia_sin_semilla_se_niega(self, tmp_path):
        """Una mesa con memoria y sin semilla.json no arrancó igual que el
        control: en v2 no corre salvo que se pida explícitamente."""
        from mesa.run_mesa import semilla_de_la_sesion
        from team_agent.persistence.team_memory_io import save_team_memory
        from team_agent.schemas.memory import TeamMemory

        save_team_memory(TeamMemory(team_name="claude-mesa"), tmp_path / "mesa")
        with pytest.raises(RuntimeError, match="--sin-semilla"):
            semilla_de_la_sesion("v2", tmp_path / "mesa",
                                 base=(str(tmp_path / "no.db"), "claude-cli", None),
                                 memoria_base_dir=tmp_path / "nada")

    def test_v2_con_memoria_propia_y_sin_semilla_pedido_avisa(self, tmp_path, capsys):
        from mesa.run_mesa import semilla_de_la_sesion
        from team_agent.persistence.team_memory_io import save_team_memory
        from team_agent.schemas.memory import TeamMemory

        save_team_memory(TeamMemory(team_name="claude-mesa"), tmp_path / "mesa")
        assert semilla_de_la_sesion("v2", tmp_path / "mesa", sin_semilla=True,
                                    base=(str(tmp_path / "no.db"), "claude-cli", None),
                                    memoria_base_dir=tmp_path / "nada") is None
        assert "aviso" in capsys.readouterr().out

    def test_sin_semilla_no_siembra_una_mesa_vacia(self, tmp_path):
        from mesa.run_mesa import semilla_de_la_sesion
        from mesa.tests.test_sembrar import _control

        c = _control(tmp_path, [(1, "completa", True)])
        assert semilla_de_la_sesion("v2", tmp_path / "mesa", sin_semilla=True,
                                    base=(str(c / "experiment.db"), "claude-cli", None),
                                    memoria_base_dir=c) is None
        assert not (tmp_path / "mesa" / "memory").exists()

    @pytest.mark.parametrize("modo", ["v2", "solo_terreno"])
    def test_una_base_de_semilla_ilegible_es_fatal_antes_de_abrir_la_sesion(self, tmp_path,
                                                                             modo):
        """La semilla existe para que los dos brazos arranquen iguales: sin el
        mapa del control la sesión correría distinta de lo declarado."""
        import json

        from mesa.run_mesa import semilla_de_la_sesion
        from mesa.sembrar import ruta_semilla
        from team_agent.persistence.team_memory_io import save_team_memory
        from team_agent.schemas.memory import TeamMemory

        save_team_memory(TeamMemory(team_name="claude-mesa"), tmp_path / "mesa")
        ruta_semilla(tmp_path / "mesa").parent.mkdir(parents=True, exist_ok=True)
        ruta_semilla(tmp_path / "mesa").write_text(json.dumps(
            {"base_db": str(tmp_path / "movida.db"), "team": "claude-cli", "hasta_sesion": 3}),
            encoding="utf-8")
        with pytest.raises(RuntimeError, match="semilla"):
            semilla_de_la_sesion(modo, tmp_path / "mesa")

    def test_parsear_acepta_sin_semilla(self):
        assert parsear(["--memoria", "v2", "--sin-semilla"]).sin_semilla is True
        assert parsear(["--memoria", "v2"]).sin_semilla is False


def test_el_lider_recibe_turnos_y_reloj_por_presupuesto():
    from mesa.run_mesa import config_del_lider
    cfg = config_del_lider(23)
    assert cfg.max_turnos == 224 and cfg.timeout_s == 316 * 60
    assert config_del_lider(6).max_turnos == 88


def test_correr_mesa_sh_pasa_memoria_y_presupuesto_con_defaults():
    texto = (Path(__file__).resolve().parents[1] / "correr_mesa.sh").read_text(encoding="utf-8")
    assert '--memoria "${MEMORIA:-v2}"' in texto
    assert '--presupuesto "${PRESUPUESTO:-23}"' in texto


def test_correr_mesa_sh_acepta_mesa_dir_y_lo_pasa():
    texto = (Path(__file__).resolve().parents[1] / "correr_mesa.sh").read_text(encoding="utf-8")
    assert 'BASE="${MESA_DIR:-mesa/experiment-mesa}"' in texto
    assert '--experiment-dir "$BASE"' in texto
    assert '"$BASE/experiment.db"' in texto


def test_correr_mesa_sh_distingue_el_rechazo_de_la_semilla():
    from mesa.run_mesa import SALIDA_SEMILLA
    texto = (Path(__file__).resolve().parents[1] / "correr_mesa.sh").read_text(encoding="utf-8")
    assert f'-eq {SALIDA_SEMILLA}' in texto and "SEMILLA RECHAZADA" in texto


@pytest.mark.parametrize("error", [RuntimeError("el control ya pasó de S0"),
                                   FileNotFoundError("no existe la base del control")])
def test_un_rechazo_de_la_semilla_sale_con_su_codigo_antes_de_todo(monkeypatch, capsys, error):
    import mesa.run_mesa as rm
    import team_agent.data.provider as provider
    import team_agent.logging_setup as logging_setup
    from team_agent.config import settings

    monkeypatch.setattr(settings, "DEBATE_MODE", settings.DEBATE_MODE)
    monkeypatch.setattr(settings, "STOP_MODE", settings.STOP_MODE)
    monkeypatch.setattr(logging_setup, "setup_logging", lambda **k: None)

    def no_llega(*a, **k):
        raise AssertionError("con la semilla rechazada no se carga nada más")
    monkeypatch.setattr(provider, "SplitProvider", no_llega)

    def rechaza(*a, **k):
        raise error
    monkeypatch.setattr(rm, "semilla_de_la_sesion", rechaza)
    assert rm.main(["--memoria", "v2"]) == rm.SALIDA_SEMILLA
    assert "SEMILLA RECHAZADA" in capsys.readouterr().out
