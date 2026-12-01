"""La sesión de la mesa, sin CLI: un `lanzar` falso que usa las herramientas
contra el laboratorio real sobre datos sintéticos."""
import json

import pytest

from mesa import herramientas
from mesa.agentes import prompt_reanudacion
from mesa.driver import ResultadoLider
from mesa.informe import InformeMesa
from mesa.persistencia import ruta_estado
from mesa.sesion import run_session_mesa
from mesa.tests.test_herramientas import IDEA
from team_agent.schemas.memory import TeamMemory
from tests.graph.test_session import BRIEF, CHALLENGER, CODIGO, LLMGuion, ProveedorFalso, clientes, split  # noqa: F401


def _cfg(tmp_path):
    from mesa.driver import ConfigLider
    return ConfigLider(modelo="m", mcp_url="", agentes_json="{}", system_prompt="s",
                       json_schema={}, max_turnos=1, timeout_s=1, binario="x")


def _lanzar_que_envia(n_envios):
    """Simula al Líder: manda n ideas distintas por la herramienta real."""
    def lanzar(cfg, prompt, transcript, session_id, resume=False, **kw):
        ctx = lanzar.ctx
        envios = []
        for i in range(n_envios):
            r = herramientas.enviar_al_laboratorio(ctx, {**IDEA, "entry_condition": f"e{i}"})
            # Lo que hace el servidor MCP tras cada llamada (mesa/servidor.py).
            ctx.anotar("enviar_al_laboratorio", {"idea": f"e{i}"}, r.model_dump_json())
            if r.strategy_id:
                envios.append({"strategy_id": r.strategy_id, "hipotesis": f"h{i}", "origen": "nueva",
                               "iteracion_de": None, "puntaje_estadistico": 7, "puntaje_operativo": 7,
                               "revisada": False, "diagnostico_forense": None})
        informe = InformeMesa(plan_inicial="p", resumen="r", envios=envios + [
            {"strategy_id": "FANTASMA", "hipotesis": "x", "origen": "nueva", "iteracion_de": None,
             "puntaje_estadistico": 1, "puntaje_operativo": 1, "revisada": True, "diagnostico_forense": None}],
            descartadas_antes_del_laboratorio=[{"hipotesis": "d", "objecion_decisiva": "o"}],
            parada="decision_propia")
        transcript.parent.mkdir(parents=True, exist_ok=True); transcript.write_text("{}\n")
        return ResultadoLider("L1", informe, {"input_tokens": 10, "output_tokens": 5, "calls": 1},
                              4, "ok", transcript)
    return lanzar


@pytest.fixture
def entorno(split, tmp_path):
    llm = LLMGuion(orchestrator=BRIEF, coder=CODIGO, challenger=CHALLENGER,
                   evaluator="narrativa", risk_manager=json.dumps(
                       {"decision": "VETO", "reason": "no convence", "position_size_hint": 0.0}))
    return llm, ProveedorFalso(split), clientes(llm), tmp_path


def test_sesion_completa_sin_store(entorno, monkeypatch):
    llm, datos, cl, tmp = entorno
    lanzar = _lanzar_que_envia(2)
    memoria = TeamMemory(team_name="claude-mesa")

    def capturar_ctx(ctx):
        lanzar.ctx = ctx
        return ctx
    monkeypatch.setattr("mesa.sesion._exponer_contexto", capturar_ctx)

    r = run_session_mesa("claude-mesa", 1, memoria, cl, datos, presupuesto=3, cfg_lider=_cfg(tmp),
                         experiment_dir=tmp, lanzar=lanzar)
    assert r.session.team == "claude-mesa" and r.session.ideas_generated == 2
    assert len(r.session.outcomes) == 2 and r.n_envios == 2
    assert r.incoherencias == 1                      # el FANTASMA
    assert r.n_descartadas == 1 and r.n_revisiones == 1
    assert memoria.total_sessions == 1 and memoria.total_ideas_generated == 2
    assert r.lider.termino == "ok"

    sidecar = tmp / "mesa" / "claude-mesa_s001_outcomes.jsonl"
    assert sidecar.exists()
    assert len(sidecar.read_text(encoding="utf-8").strip().splitlines()) == len(r.session.outcomes)
    assert ruta_estado(tmp, "claude-mesa", 1).exists()

    # El registro auditable de llamadas a herramientas también se persiste.
    registro = tmp / "mesa" / "claude-mesa_s001_registro.jsonl"
    assert registro.exists()
    lineas = registro.read_text(encoding="utf-8").strip().splitlines()
    assert len(lineas) == len(lanzar.ctx.registro) == 2
    assert json.loads(lineas[0])["herramienta"] == "enviar_al_laboratorio"

    assert r.metricas is not None
    assert r.metricas.reparto == {"sin_mapa": 2}
    assert r.metricas.n_iteraciones_enviadas == 0


def test_si_medir_revienta_la_sesion_sigue_sin_metricas(entorno, monkeypatch):
    llm, datos, cl, tmp = entorno
    lanzar = _lanzar_que_envia(1)
    monkeypatch.setattr("mesa.sesion._exponer_contexto", lambda ctx: setattr(lanzar, "ctx", ctx) or ctx)

    def revienta(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr("mesa.sesion.medir", revienta)
    r = run_session_mesa("claude-mesa", 1, TeamMemory(team_name="claude-mesa"), cl, datos,
                         presupuesto=1, cfg_lider=_cfg(tmp), experiment_dir=tmp, lanzar=lanzar)
    assert r.metricas is None and r.n_envios == 1


def _espiar_cierre(monkeypatch):
    visto = {}
    import mesa.sesion as sesion
    real = sesion.cerrar_memoria

    def espia(*a, **k):
        visto.update(k)
        return real(*a, **k)
    monkeypatch.setattr("mesa.sesion.cerrar_memoria", espia)
    return visto


def _con_reglas(lanzar_base):
    """El Líder de `_lanzar_que_envia`, con reglas del Forense en el informe:
    una en `reglas_candidatas`, otra y la misma en los diagnósticos de los envíos."""
    def lanzar(cfg, prompt, transcript, session_id, resume=False, **kw):
        lanzar_base.ctx = lanzar.ctx
        res = lanzar_base(cfg, prompt, transcript, session_id, resume=resume, **kw)
        d = res.informe.model_dump()
        regla_a = {"pattern": "A", "scope": {"symbol": "ndx"}}
        regla_b = {"pattern": "B", "scope": {}}
        d["reglas_candidatas"] = [regla_a]
        d["envios"][0]["forense"] = {"etapa": "evaluacion", "causa": "c",
                                     "recomendacion": "iterar", "regla_candidata": regla_b}
        d["envios"][1]["forense"] = {"etapa": "evaluacion", "causa": "c",
                                     "recomendacion": "cambiar_de_celda",
                                     "regla_candidata": regla_a}
        res.informe = InformeMesa.model_validate(d)
        return res
    return lanzar


def test_las_reglas_candidatas_del_forense_llegan_al_cierre(entorno, monkeypatch):
    llm, datos, cl, tmp = entorno
    lanzar = _con_reglas(_lanzar_que_envia(1))
    monkeypatch.setattr("mesa.sesion._exponer_contexto", lambda ctx: setattr(lanzar, "ctx", ctx) or ctx)
    visto = _espiar_cierre(monkeypatch)
    run_session_mesa("claude-mesa", 1, TeamMemory(team_name="claude-mesa"), cl, datos,
                     presupuesto=1, cfg_lider=_cfg(tmp), experiment_dir=tmp, lanzar=lanzar)
    # Sin duplicados por patrón: primero las del informe, luego las de los envíos.
    assert visto["reglas_candidatas"] == [{"pattern": "A", "scope": {"symbol": "ndx"}},
                                          {"pattern": "B", "scope": {}}]


def test_sin_reglas_candidatas_el_cierre_recibe_none(entorno, monkeypatch):
    llm, datos, cl, tmp = entorno
    lanzar = _lanzar_que_envia(1)
    monkeypatch.setattr("mesa.sesion._exponer_contexto", lambda ctx: setattr(lanzar, "ctx", ctx) or ctx)
    visto = _espiar_cierre(monkeypatch)
    run_session_mesa("claude-mesa", 1, TeamMemory(team_name="claude-mesa"), cl, datos,
                     presupuesto=1, cfg_lider=_cfg(tmp), experiment_dir=tmp, lanzar=lanzar)
    assert "reglas_candidatas" in visto and visto["reglas_candidatas"] is None


def test_sin_informe_el_cierre_recibe_none(entorno, monkeypatch):
    llm, datos, cl, tmp = entorno
    base = _lanzar_que_envia(1)

    def lanzar(cfg, prompt, transcript, session_id, resume=False, **kw):
        base.ctx = lanzar.ctx
        res = base(cfg, prompt, transcript, session_id, resume=resume, **kw)
        res.informe = None
        return res
    monkeypatch.setattr("mesa.sesion._exponer_contexto", lambda ctx: setattr(lanzar, "ctx", ctx) or ctx)
    visto = _espiar_cierre(monkeypatch)
    run_session_mesa("claude-mesa", 1, TeamMemory(team_name="claude-mesa"), cl, datos,
                     presupuesto=1, cfg_lider=_cfg(tmp), experiment_dir=tmp, lanzar=lanzar)
    assert "reglas_candidatas" in visto and visto["reglas_candidatas"] is None


def test_sin_memoria_no_corre_el_aprendiz(entorno, monkeypatch):
    llm, datos, cl, tmp = entorno
    lanzar = _lanzar_que_envia(1)
    monkeypatch.setattr("mesa.sesion._exponer_contexto", lambda ctx: setattr(lanzar, "ctx", ctx) or ctx)
    llamado = []
    monkeypatch.setattr("team_agent.graph.session.run_aprendiz",
                        lambda *a, **k: llamado.append(1) or [])
    cl.aprendiz = llm
    run_session_mesa("claude-mesa", 1, TeamMemory(team_name="claude-mesa"), cl, datos, presupuesto=1,
                     cfg_lider=_cfg(tmp), experiment_dir=tmp, lanzar=lanzar, modo_memoria="sin_memoria")
    assert llamado == []


def test_reanudar_reserva_los_envios_usados_y_pide_continuar(entorno):
    llm, datos, cl, tmp = entorno
    llamadas = []

    def lanzar(cfg, prompt, transcript, session_id, resume=False, **kw):
        llamadas.append({"prompt": prompt, "session_id": session_id, "resume": resume})
        informe = InformeMesa(plan_inicial="p", resumen="r", envios=[],
                              descartadas_antes_del_laboratorio=[], parada="decision_propia")
        transcript.parent.mkdir(parents=True, exist_ok=True); transcript.write_text("{}\n")
        return ResultadoLider(session_id, informe, {"input_tokens": 1, "output_tokens": 1, "calls": 1},
                              1, "ok", transcript)

    run_session_mesa("claude-mesa", 1, TeamMemory(team_name="claude-mesa"), cl, datos, presupuesto=3,
                     cfg_lider=_cfg(tmp), experiment_dir=tmp, lanzar=lanzar,
                     reanudar={"session_id": "L1", "envios_usados": 2})

    assert len(llamadas) == 1
    assert llamadas[0]["resume"] is True
    assert llamadas[0]["session_id"] == "L1"
    assert llamadas[0]["prompt"] == prompt_reanudacion(1)          # 3 - 2 usados = 1 restante

    estado = json.loads(ruta_estado(tmp, "claude-mesa", 1).read_text(encoding="utf-8"))
    assert estado["session_id"] == "L1"
    assert estado["envios_usados"] >= 2


def test_reanudar_recupera_los_outcomes_del_primer_tramo(entorno, monkeypatch):
    """El primer tramo ya gastó envíos y ya produjo aprobadas y vetos: si al
    reanudar no vuelven a `ctx.outcomes`, no llegan a memoria, ni al aprendiz,
    ni a `n_approved` — la sesión terminaría contando solo el segundo tramo."""
    from datetime import date

    from mesa.contexto import ContextoMesa
    from team_agent.agents.researcher import signature
    from team_agent.graph.session import StrategyOutcome
    from team_agent.schemas.memory import ApprovedStrategy
    from team_agent.schemas.strategy import StrategyIdea

    llm, datos, cl, tmp = entorno
    aprobada = ApprovedStrategy(
        id="S_TRAMO1", name="del primer tramo", source="self-generated", type="mean_reversion",
        idea_signature="f", symbol="xauusd", timeframe="1h", code="", best_params={},
        insample_sharpe=1.0, outsample_sharpe=1.2, sharpe_ratio=1.2, sortino_ratio=1.0,
        max_drawdown=-0.1, n_trades_is=60, n_trades_oos=60, approved_date=date.today(),
        status="ACTIVE")
    monkeypatch.setattr(herramientas, "procesar_idea",
                        lambda idea, *a, **kw: StrategyOutcome(
                            idea=idea, strategy_id="S_TRAMO1", approved=True, n_trades_is=60,
                            n_trades_oos=60, approved_record=aprobada))

    # --- tramo 1: un envío que aprueba y deja su sidecar ---
    ctx1 = ContextoMesa(datos=datos, clients=cl, memory=TeamMemory(team_name="claude-mesa"),
                        store=None, team="claude-mesa", session_number=1, presupuesto=3,
                        modo_memoria="completa", modo_debate="una_pasada", modo_stop="sin_stop",
                        market_regime=None, evaluadas=set(), experiment_dir=tmp)
    assert herramientas.enviar_al_laboratorio(ctx1, IDEA).decision == "aprobada"

    # --- tramo 2: proceso nuevo, memoria fresca, el Líder no manda nada ---
    def lanzar(cfg, prompt, transcript, session_id, resume=False, **kw):
        informe = InformeMesa(plan_inicial="p", resumen="r", envios=[],
                              descartadas_antes_del_laboratorio=[], parada="decision_propia")
        transcript.parent.mkdir(parents=True, exist_ok=True); transcript.write_text("{}\n")
        return ResultadoLider(session_id, informe, {"input_tokens": 1, "output_tokens": 1, "calls": 1},
                              1, "ok", transcript)

    visto = {}
    monkeypatch.setattr("mesa.sesion._exponer_contexto",
                        lambda ctx: visto.setdefault("ctx", ctx) or ctx)
    memoria = TeamMemory(team_name="claude-mesa")
    r = run_session_mesa("claude-mesa", 1, memoria, cl, datos, presupuesto=3, cfg_lider=_cfg(tmp),
                         experiment_dir=tmp, lanzar=lanzar,
                         reanudar={"session_id": "L1", "envios_usados": 1})

    assert [s.id for s in memoria.active_strategies] == ["S_TRAMO1"]
    assert r.session.ideas_generated == 1 and len(r.session.approved) == 1
    assert memoria.total_ideas_generated == 1 and memoria.total_approved == 1
    assert r.n_envios == 1
    # Un reenvío de la misma idea en el segundo tramo no habría gastado envío.
    assert signature(StrategyIdea(**IDEA)) in visto["ctx"].evaluadas


def test_reanudar_reserva_hasta_el_ultimo_envio_del_sidecar(entorno, monkeypatch):
    """El estado en disco puede haber quedado atrás del sidecar: el proceso
    murió entre reservar el envío y reescribir `estado/`. Manda el mayor."""
    from mesa import persistencia
    from team_agent.graph.session import StrategyOutcome
    from team_agent.schemas.strategy import StrategyIdea

    llm, datos, cl, tmp = entorno
    for n in (1, 2, 3):
        persistencia.escribir_sidecar(
            tmp, "claude-mesa", 1,
            StrategyOutcome(idea=StrategyIdea(**{**IDEA, "entry_condition": f"e{n}"}),
                            strategy_id=f"S{n}"), n)

    prompts = []

    def lanzar(cfg, prompt, transcript, session_id, resume=False, **kw):
        prompts.append(prompt)
        transcript.parent.mkdir(parents=True, exist_ok=True); transcript.write_text("{}\n")
        return ResultadoLider(session_id, None, {}, 1, "ok", transcript)

    r = run_session_mesa("claude-mesa", 1, TeamMemory(team_name="claude-mesa"), cl, datos,
                         presupuesto=5, cfg_lider=_cfg(tmp), experiment_dir=tmp, lanzar=lanzar,
                         reanudar={"session_id": "L1", "envios_usados": 1})

    assert r.n_envios == 3 and r.session.ideas_generated == 3
    assert prompts == [prompt_reanudacion(2)]


def test_reanudar_recupera_las_iteraciones_del_sidecar(entorno, monkeypatch):
    from mesa import persistencia
    from team_agent.graph.session import StrategyOutcome
    from team_agent.schemas.strategy import StrategyIdea

    llm, datos, cl, tmp = entorno
    for n, it in ((1, None), (2, "S1")):
        persistencia.escribir_sidecar(
            tmp, "claude-mesa", 1,
            StrategyOutcome(idea=StrategyIdea(**{**IDEA, "entry_condition": f"e{n}"}),
                            strategy_id=f"S{n}"), n, iteracion_de=it)

    def lanzar(cfg, prompt, transcript, session_id, resume=False, **kw):
        transcript.parent.mkdir(parents=True, exist_ok=True); transcript.write_text("{}\n")
        return ResultadoLider(session_id, None, {}, 1, "ok", transcript)

    visto = {}
    monkeypatch.setattr("mesa.sesion._exponer_contexto", lambda ctx: visto.setdefault("ctx", ctx))
    run_session_mesa("claude-mesa", 1, TeamMemory(team_name="claude-mesa"), cl, datos,
                     presupuesto=5, cfg_lider=_cfg(tmp), experiment_dir=tmp, lanzar=lanzar,
                     reanudar={"session_id": "L1", "envios_usados": 2})
    assert visto["ctx"].iteraciones == {2: "S1"}


def _store_con_una_previa(tmp):
    import sqlite3

    from team_agent.persistence.db import apply_schema
    from team_agent.persistence.session_io import SessionStore

    conn = sqlite3.connect(":memory:", check_same_thread=False)
    # `apply_schema` lee las filas por nombre; el brief lo omitía.
    conn.row_factory = sqlite3.Row
    apply_schema(conn)
    conn.execute(
        "INSERT INTO strategies (id, idea_id, team, session_num, name, symbol, timeframe,"
        " status, code_file, param_space, best_params, created_at, config_sha)"
        " VALUES ('TREN_xauusd_4h_a','i','claude-mesa',1,'n','xauusd','4h','VETOED','f.py',"
        "'{}','{}','2026-01-01','sha')")
    conn.commit()
    return SessionStore(conn, tmp, "claude-mesa", 2, "sha")


# La Parte C se apoya en esto: `ctx.terreno` es None en todo brazo en que
# `ve_terreno(modo)` es False, aunque haya base de la que calcularlo.
@pytest.mark.parametrize("modo, ve", [("v2", True), ("solo_terreno", True),
                                      ("completa", False), ("sin_memoria", False),
                                      ("solo_vetos", False)])
def test_el_mapa_queda_en_el_contexto_solo_si_el_brazo_lo_ve(entorno, monkeypatch, modo, ve):
    llm, datos, cl, tmp = entorno
    lanzar = _lanzar_que_envia(0)
    monkeypatch.setattr("mesa.sesion._exponer_contexto",
                        lambda ctx: setattr(lanzar, "ctx", ctx) or ctx)
    run_session_mesa("claude-mesa", 2, TeamMemory(team_name="claude-mesa"), cl, datos,
                     presupuesto=1, cfg_lider=_cfg(tmp), experiment_dir=tmp,
                     store=_store_con_una_previa(tmp), lanzar=lanzar, modo_memoria=modo)
    if ve:
        assert lanzar.ctx.terreno.hasta_sesion == 1
        assert lanzar.ctx.terreno_texto.startswith("MAPA DEL TERRENO")
    else:
        assert lanzar.ctx.terreno is None and lanzar.ctx.terreno_texto is None
    assert (tmp / "memory" / "v2" / "claude-mesa_s002.json").exists()


def test_v2_un_fallo_del_mapa_no_tumba_la_sesion_de_la_mesa(entorno, monkeypatch, caplog):
    """decisions/0073: el mapa revienta, se registra y la mesa arranca sin él."""
    import logging
    import sqlite3

    def revienta(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("team_agent.agents.terreno.mapa_de_terreno", revienta)
    monkeypatch.setattr(logging.getLogger("team_agent"), "propagate", True)
    caplog.set_level(logging.ERROR, logger="team_agent")
    llm, datos, cl, tmp = entorno
    lanzar = _lanzar_que_envia(0)
    monkeypatch.setattr("mesa.sesion._exponer_contexto",
                        lambda ctx: setattr(lanzar, "ctx", ctx) or ctx)
    run_session_mesa("claude-mesa", 2, TeamMemory(team_name="claude-mesa"), cl, datos,
                     presupuesto=1, cfg_lider=_cfg(tmp), experiment_dir=tmp,
                     store=_store_con_una_previa(tmp), lanzar=lanzar, modo_memoria="v2")
    assert lanzar.ctx.terreno is None and lanzar.ctx.terreno_texto is None
    assert "database is locked" in caplog.text
    assert (tmp / "memory" / "v2" / "claude-mesa_s002.json").exists()


def test_v2_con_semilla_ve_el_terreno_del_control(entorno, monkeypatch, tmp_path_factory):
    from mesa.tests.test_sembrar import _control
    from mesa.sembrar import Semilla

    llm, datos, cl, tmp = entorno
    c = _control(tmp_path_factory.mktemp("semilla"), [(1, "completa", True)],
                 estrategias=[("TREN_xauusd_4h_a", 1)])
    lanzar = _lanzar_que_envia(0)
    monkeypatch.setattr("mesa.sesion._exponer_contexto",
                        lambda ctx: setattr(lanzar, "ctx", ctx) or ctx)
    run_session_mesa("claude-mesa", 1, TeamMemory(team_name="claude-mesa"), cl, datos,
                     presupuesto=1, cfg_lider=_cfg(tmp), experiment_dir=tmp, lanzar=lanzar,
                     modo_memoria="v2",
                     semilla=Semilla(str(c / "experiment.db"), "claude-cli", 1))
    assert [x.envios for x in lanzar.ctx.terreno.celdas] == [1]
    assert lanzar.ctx.terreno_texto.startswith("MAPA DEL TERRENO")


def test_con_semilla_un_brazo_sin_terreno_sigue_sin_terreno(entorno, monkeypatch,
                                                           tmp_path_factory):
    from mesa.tests.test_sembrar import _control
    from mesa.sembrar import Semilla

    llm, datos, cl, tmp = entorno
    c = _control(tmp_path_factory.mktemp("semilla"), [(1, "completa", True)],
                 estrategias=[("TREN_xauusd_4h_a", 1)])
    lanzar = _lanzar_que_envia(0)
    monkeypatch.setattr("mesa.sesion._exponer_contexto",
                        lambda ctx: setattr(lanzar, "ctx", ctx) or ctx)
    run_session_mesa("claude-mesa", 1, TeamMemory(team_name="claude-mesa"), cl, datos,
                     presupuesto=1, cfg_lider=_cfg(tmp), experiment_dir=tmp, lanzar=lanzar,
                     modo_memoria="completa",
                     semilla=Semilla(str(c / "experiment.db"), "claude-cli", 1))
    assert lanzar.ctx.terreno is None and lanzar.ctx.terreno_texto is None


def test_v2_una_semilla_ilegible_es_fatal_antes_del_lider(entorno, monkeypatch, tmp_path):
    """La semilla existe para que los dos brazos arranquen iguales: si la base
    del control no se puede leer, la sesión no arranca (el fallback de
    decisions/0073 queda solo para el mapa propio de la mesa)."""
    from mesa.sembrar import Semilla

    llm, datos, cl, tmp = entorno
    lanzados = []

    def lanzar(*a, **k):
        lanzados.append(1)
        raise AssertionError("el Líder no debía arrancar")

    with pytest.raises(RuntimeError, match="semilla"):
        run_session_mesa("claude-mesa", 2, TeamMemory(team_name="claude-mesa"), cl, datos,
                         presupuesto=1, cfg_lider=_cfg(tmp), experiment_dir=tmp,
                         store=_store_con_una_previa(tmp), lanzar=lanzar, modo_memoria="v2",
                         semilla=Semilla(str(tmp / "no-existe.db"), "claude-cli", 1))
    assert lanzados == []


def _mapa_de_prueba():
    from team_agent.agents.terreno import Celda, MapaTerreno
    return MapaTerreno("claude-mesa", 0, (Celda("tendencia", "4h", "xauusd", 12, 3, 2, 3, 4),
                                          Celda("pares", "2h", "par:fx/fx", 31, 0, 5, 10, 16)))


def _lanzar_que_guarda(prompts):
    def lanzar(cfg, prompt, transcript, session_id, resume=False, **kw):
        prompts.append(prompt)
        transcript.parent.mkdir(parents=True, exist_ok=True); transcript.write_text("{}\n")
        return ResultadoLider(session_id, None, {}, 1, "ok", transcript)
    return lanzar


def _con_mapa(visto):
    def enganche(ctx):
        ctx.terreno = _mapa_de_prueba()
        visto["ctx"] = ctx
        return ctx
    return enganche


def test_el_plan_de_reparto_entra_en_el_encargo(entorno, monkeypatch):
    llm, datos, cl, tmp = entorno
    prompts, visto = [], {}
    monkeypatch.setattr("mesa.sesion._exponer_contexto", _con_mapa(visto))
    run_session_mesa("claude-mesa", 1, TeamMemory(team_name="claude-mesa"), cl, datos,
                     presupuesto=23, cfg_lider=_cfg(tmp), experiment_dir=tmp,
                     lanzar=_lanzar_que_guarda(prompts), modo_memoria="v2")
    assert "PLAN DE REPARTO" in prompts[0] and "tendencia 4h xauusd: 3 de 12" in prompts[0]
    assert visto["ctx"].cuotas.presupuesto == 23 and visto["ctx"].reparto is not None


@pytest.mark.parametrize("modo", ["completa", "sin_memoria", "solo_vetos"])
def test_sin_terreno_no_hay_plan_ni_reparto(entorno, monkeypatch, modo):
    """Los brazos que no ven el terreno no reciben plan ni regla de saturación,
    aunque algo le hubiera dejado un mapa al contexto."""
    llm, datos, cl, tmp = entorno
    prompts, visto = [], {}
    monkeypatch.setattr("mesa.sesion._exponer_contexto", _con_mapa(visto))
    run_session_mesa("claude-mesa", 1, TeamMemory(team_name="claude-mesa"), cl, datos,
                     presupuesto=23, cfg_lider=_cfg(tmp), experiment_dir=tmp,
                     lanzar=_lanzar_que_guarda(prompts), modo_memoria=modo)
    assert "PLAN DE REPARTO" not in prompts[0]
    assert visto["ctx"].reparto is None and visto["ctx"].cuotas is None


def test_reanudar_restaura_las_celdas_y_el_cupo_de_saturadas(entorno, monkeypatch):
    from mesa import persistencia
    from team_agent.graph.session import StrategyOutcome
    from team_agent.schemas.strategy import StrategyIdea

    llm, datos, cl, tmp = entorno
    par = StrategyIdea(**{**IDEA, "type": "pairs_trading", "instruments": ["gbpusd", "eurusd"],
                          "timeframe": "2h"})
    persistencia.escribir_sidecar(tmp, "claude-mesa", 1,
                                  StrategyOutcome(idea=par, strategy_id="S1"), 1, iteracion_de="S0")
    visto = {}
    monkeypatch.setattr("mesa.sesion._exponer_contexto", _con_mapa(visto))
    run_session_mesa("claude-mesa", 1, TeamMemory(team_name="claude-mesa"), cl, datos,
                     presupuesto=6, cfg_lider=_cfg(tmp), experiment_dir=tmp,
                     lanzar=_lanzar_que_guarda([]), modo_memoria="v2",
                     reanudar={"session_id": "L1", "envios_usados": 1})
    assert visto["ctx"].celdas_enviadas == {1: (("pares", "2h", "par:fx/fx"), "saturada")}
    assert visto["ctx"].saturadas_usadas == 1
    assert visto["ctx"].celdas_saturadas_tomadas == {("pares", "2h", "par:fx/fx")}
