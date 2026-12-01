import json
import sqlite3
from datetime import date

from mesa import persistencia as p
from team_agent.agents.researcher import signature
from team_agent.graph.session import StrategyOutcome
from team_agent.schemas.memory import ApprovedStrategy, VetoRecord
from team_agent.schemas.strategy import StrategyIdea

IDEA = dict(name="n", source="self-generated", type="mean_reversion", rationale="r",
            entry_condition="e", exit_condition="x", instruments=["ndx"], timeframe="4h",
            risk_profile="moderate", regime_fit=[], param_hints={})


def _aprobada(sid="S1"):
    return ApprovedStrategy(
        id=sid, name="b", source="self-generated", type="mean_reversion",
        idea_signature="f", symbol="ndx", timeframe="4h", code="", best_params={},
        insample_sharpe=1.0, outsample_sharpe=1.0, sharpe_ratio=1.0, sortino_ratio=1.0,
        max_drawdown=-0.1, n_trades_is=60, n_trades_oos=60, approved_date=date.today(),
        status="ACTIVE")


def _veto():
    return VetoRecord(id="v1", strategy_name="a", strategy_type="mean_reversion", scope={},
                      veto_reason="no convence", veto_date=date.today(), session_number=1)


def test_tabla_mesa_sessions_es_idempotente_y_guarda():
    conn = sqlite3.connect(":memory:")
    p.asegurar_tabla(conn); p.asegurar_tabla(conn)
    p.guardar_sesion_mesa(conn, "sid", "claude-mesa", 1, "L1", 23, 5, 2, 3, "ok",
                          "transcripts/claude-mesa_s001.jsonl", '{"parada": "sin_hipotesis"}')
    fila = conn.execute("SELECT session_num, n_envios, termino, informe FROM mesa_sessions").fetchone()
    assert fila == (1, 5, "ok", '{"parada": "sin_hipotesis"}')


def test_rutas_y_estado(tmp_path):
    assert p.ruta_transcript(tmp_path, "claude-mesa", 7).name == "claude-mesa_s007.jsonl"
    r = p.ruta_estado(tmp_path, "claude-mesa", 7)
    assert p.cargar_estado(r) is None
    p.guardar_estado(r, {"session_id": "L1", "envios_usados": 4})
    assert p.cargar_estado(r) == {"session_id": "L1", "envios_usados": 4}


def test_sidecar_una_linea_por_outcome(tmp_path):
    idea = StrategyIdea(**IDEA)
    o = StrategyOutcome(idea=idea, strategy_id="S1", approved=True)
    p.escribir_sidecar(tmp_path, "claude-mesa", 1, o, 1)
    p.escribir_sidecar(tmp_path, "claude-mesa", 1, o, 2)
    lineas = (tmp_path / "mesa" / "claude-mesa_s001_outcomes.jsonl").read_text().splitlines()
    assert len(lineas) == 2 and json.loads(lineas[0])["strategy_id"] == "S1"
    assert [json.loads(l)["n"] for l in lineas] == [1, 2]


class TestSidecarCompleto:
    """El sidecar es el registro entero del outcome: al reanudar hay que poder
    rehacer lo que el primer tramo mandó a memoria (vetos y aprobadas)."""

    def test_guarda_y_relee_una_aprobada_con_su_registro(self, tmp_path):
        idea = StrategyIdea(**IDEA)
        o = StrategyOutcome(idea=idea, strategy_id="S1", approved=True, n_trades_is=70,
                            n_trades_oos=61, challenger_verdict="PASS",
                            challenger_verdict_r1="FAIL", risk_manager_consulted=True,
                            approved_record=_aprobada())
        p.escribir_sidecar(tmp_path, "claude-mesa", 3, o, 4)

        filas = p.leer_sidecar(tmp_path, "claude-mesa", 3)
        assert len(filas) == 1
        assert filas[0]["n"] == 4 and filas[0]["firma"] == signature(idea)

        vuelto = p.outcome_desde(filas[0])
        assert vuelto.strategy_id == "S1" and vuelto.approved is True
        assert vuelto.n_trades_is == 70 and vuelto.n_trades_oos == 61
        assert vuelto.challenger_verdict == "PASS" and vuelto.challenger_verdict_r1 == "FAIL"
        assert vuelto.risk_manager_consulted is True
        assert vuelto.idea == idea
        assert vuelto.approved_record == _aprobada()
        assert vuelto.veto_record is None

    def test_guarda_y_relee_un_veto(self, tmp_path):
        o = StrategyOutcome(idea=StrategyIdea(**IDEA), strategy_id="S2", dropped_at="gates",
                            reason="no pasó", veto_record=_veto())
        p.escribir_sidecar(tmp_path, "claude-mesa", 3, o, 1)
        vuelto = p.outcome_desde(p.leer_sidecar(tmp_path, "claude-mesa", 3)[0])
        assert vuelto.dropped_at == "gates" and vuelto.reason == "no pasó"
        assert vuelto.veto_record == _veto() and vuelto.approved_record is None

    def test_sin_archivo_es_lista_vacia(self, tmp_path):
        assert p.leer_sidecar(tmp_path, "claude-mesa", 9) == []

    def test_el_sidecar_conserva_las_metricas_de_ajuste(self, tmp_path):
        o = StrategyOutcome(idea=StrategyIdea(**IDEA), strategy_id="S3",
                            dropped_at="gates", reason="sin meseta: solo el 4%",
                            veto_record=_veto())
        o.sharpe_ajuste, o.ancho_meseta, o.parametros = 1.1, 0.04, {"periodo": 12}
        o.sharpe_ajuste_costes_x2, o.ratio_coste_expectancy = -0.31, 0.62
        o.dsr_ajuste = 0.81

        p.escribir_sidecar(tmp_path, "claude-mesa", 5, o, 1)
        vuelto = p.outcome_desde(p.leer_sidecar(tmp_path, "claude-mesa", 5)[0])

        assert vuelto.sharpe_ajuste == 1.1
        assert vuelto.ancho_meseta == 0.04
        assert vuelto.parametros == {"periodo": 12}
        assert vuelto.sharpe_ajuste_costes_x2 == -0.31
        assert vuelto.ratio_coste_expectancy == 0.62
        assert vuelto.dsr_ajuste == 0.81

    def test_el_sidecar_lleva_iteracion_de(self, tmp_path):
        o = StrategyOutcome(idea=StrategyIdea(**IDEA), strategy_id="S5")
        p.escribir_sidecar(tmp_path, "claude-mesa", 4, o, 2, iteracion_de="S1")
        p.escribir_sidecar(tmp_path, "claude-mesa", 4, o, 3)
        filas = p.leer_sidecar(tmp_path, "claude-mesa", 4)
        assert [f["iteracion_de"] for f in filas] == ["S1", None]

    def test_un_sidecar_viejo_sin_las_metricas_se_relee(self, tmp_path):
        """Las sesiones de humo ya corridas no llevan los campos nuevos y una
        reanudación no puede reventar por eso."""
        o = StrategyOutcome(idea=StrategyIdea(**IDEA), strategy_id="S4")
        p.escribir_sidecar(tmp_path, "claude-mesa", 6, o, 1)
        fila = p.leer_sidecar(tmp_path, "claude-mesa", 6)[0]
        for clave in ("sharpe_ajuste", "ancho_meseta", "parametros",
                      "sharpe_ajuste_costes_x2", "ratio_coste_expectancy"):
            fila.pop(clave, None)
        vuelto = p.outcome_desde(fila)
        assert vuelto.sharpe_ajuste is None and vuelto.parametros is None


def test_registro_se_escribe_como_jsonl(tmp_path):
    p.escribir_registro(tmp_path, "claude-mesa", 2,
                        [{"herramienta": "ficha_instrumento", "args": {"symbol": "ndx"}},
                         {"herramienta": "consultar_memoria", "args": {}}])
    lineas = (tmp_path / "mesa" / "claude-mesa_s002_registro.jsonl").read_text(
        encoding="utf-8").splitlines()
    assert len(lineas) == 2
    assert json.loads(lineas[0])["herramienta"] == "ficha_instrumento"


_TABLA_DEL_HUMO = """
CREATE TABLE mesa_sessions (
  session_id TEXT PRIMARY KEY, team TEXT NOT NULL, session_num INTEGER NOT NULL,
  leader_session_id TEXT, presupuesto INTEGER, n_envios INTEGER, n_revisiones INTEGER,
  n_descartadas INTEGER, termino TEXT, transcript_file TEXT, informe TEXT,
  created_at TEXT NOT NULL);
INSERT INTO mesa_sessions VALUES ('viejo', 'claude-mesa', 5, 'L', 6, 6, 1, 9, 'ok', 't', NULL, 'x');
"""


class TestMigracion:
    def test_la_tabla_del_humo_gana_las_columnas_y_conserva_la_fila(self):
        conn = sqlite3.connect(":memory:")
        conn.executescript(_TABLA_DEL_HUMO)
        p.asegurar_tabla(conn)
        p.asegurar_tabla(conn)                                   # idempotente
        columnas = {f[1] for f in conn.execute("PRAGMA table_info(mesa_sessions)")}
        assert {n for n, _ in p.COLUMNAS_METRICAS} <= columnas
        assert conn.execute("SELECT n_envios, tokens_subagentes FROM mesa_sessions").fetchone() == (6, None)

    def test_las_columnas_salen_de_metricas_mesa(self):
        from dataclasses import fields
        from mesa.metricas import MetricasMesa
        assert [n for n, _ in p.COLUMNAS_METRICAS] == [f.name for f in fields(MetricasMesa)]

    def test_las_tres_columnas_de_los_rechazos_y_la_cache_existen(self):
        nombres = dict(p.COLUMNAS_METRICAS)
        assert nombres["n_fichas_en_cache"] == "INTEGER"
        assert nombres["n_celda_saturada"] == "INTEGER"
        assert nombres["n_idea_invalida"] == "INTEGER"
        assert nombres["reparto"] == "TEXT"

    def test_guarda_las_metricas_y_los_dict_como_json(self):
        from mesa.metricas import MetricasMesa
        conn = sqlite3.connect(":memory:")
        p.asegurar_tabla(conn)
        m = MetricasMesa(n_turnos=88, tokens_subagentes=63000, n_subagentes={"forense": 2},
                         reparto={"nueva": 1})
        p.guardar_sesion_mesa(conn, "sid", "claude-mesa", 1, "L1", 6, 5, 0, 1, "ok", "t", None,
                              metricas=m)
        fila = conn.execute("SELECT n_turnos, tokens_subagentes, n_subagentes, reparto "
                            "FROM mesa_sessions").fetchone()
        assert fila[:2] == (88, 63000)
        assert json.loads(fila[2]) == {"forense": 2} and json.loads(fila[3]) == {"nueva": 1}

    def test_sin_metricas_las_columnas_quedan_nulas(self):
        conn = sqlite3.connect(":memory:")
        p.asegurar_tabla(conn)
        p.guardar_sesion_mesa(conn, "sid", "claude-mesa", 1, "L1", 6, 5, 0, 1, "ok", "t", None)
        assert conn.execute("SELECT n_turnos FROM mesa_sessions").fetchone() == (None,)

    def test_guarda_sobre_la_tabla_migrada_del_humo(self):
        from mesa.metricas import MetricasMesa
        conn = sqlite3.connect(":memory:")
        conn.executescript(_TABLA_DEL_HUMO)
        p.asegurar_tabla(conn)
        p.guardar_sesion_mesa(conn, "nuevo", "claude-mesa", 6, "L", 6, 6, 0, 0, "ok", "t", None,
                              metricas=MetricasMesa(n_fichas_en_cache=3))
        assert conn.execute("SELECT session_id, n_fichas_en_cache FROM mesa_sessions "
                            "ORDER BY session_num").fetchall() == [("viejo", None), ("nuevo", 3)]
