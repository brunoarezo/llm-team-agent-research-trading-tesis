"""Lo que una sesión aprende llega a la siguiente.

Durante seis sesiones la memoria se creaba vacía, nadie la cargaba y nadie la
guardaba: `experiment/memory/` estaba vacío y el Orchestrator decía "el universo
está vacío" en todas. La curva de aprendizaje que la tesis quiere medir era
plana por construcción (decisions/0046).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import date

import pandas as pd
import pytest

from team_agent.config.settings import DESIGN_RULES_MAX
from team_agent.graph import session as ses
from team_agent.persistence.db import apply_schema
from team_agent.persistence.team_memory_io import load_team_memory, save_team_memory
from team_agent.schemas.memory import ApprovedStrategy, DesignRule, TeamMemory, VetoRecord
from team_agent.schemas.strategy import StrategyIdea


def _idea(nombre: str) -> StrategyIdea:
    return StrategyIdea(
        name=nombre, source="self-generated", type="momentum", rationale="r",
        entry_condition="entra", exit_condition="sale", instruments=["xauusd"],
        timeframe="1h", risk_profile="moderate", regime_fit=["bull"], param_hints={})


class _Split:
    def __init__(self):
        idx = pd.date_range("2018-01-01", periods=10, freq="h")
        self.in_sample = pd.DataFrame({"close": range(10)}, index=idx)
        self.out_of_sample = pd.DataFrame({"close": range(10)}, index=idx)
        self.cut = idx[5]


class _Proveedor:
    def get(self, symbol, timeframe):
        return _Split()


def _aprobada(nombre: str) -> ApprovedStrategy:
    return ApprovedStrategy(
        id=f"id_{nombre}", name=nombre, source="self-generated", type="momentum",
        idea_signature=f"firma_{nombre}", symbol="xauusd", timeframe="1h",
        code="...", best_params={"p": 1}, insample_sharpe=1.0, outsample_sharpe=1.5,
        sharpe_ratio=1.5, sortino_ratio=2.0, max_drawdown=-0.1,
        n_trades_is=80, n_trades_oos=75, approved_date=date.today(), status="ACTIVE")


class TestPersistencia:
    def test_ida_y_vuelta_completa(self, tmp_path):
        m = TeamMemory(team_name="kimi", total_sessions=3, total_approved=1)
        m.active_strategies.append(_aprobada("Donchian"))
        m.vetoed_strategies.append(VetoRecord(
            id="v1", strategy_name="RSI", strategy_type="mean_reversion",
            idea_signature="f1", scope={"symbol": "sp500"}, veto_reason="sin edge",
            veto_date=date.today(), challenger_verdict="STRONG_REJECT",
            auto_veto_triggered=True, session_number=2))
        save_team_memory(m, tmp_path)

        leida = load_team_memory("kimi", tmp_path)
        assert leida.total_sessions == 3
        assert [s.name for s in leida.active_strategies] == ["Donchian"]
        assert leida.vetoed_strategies[0].veto_reason == "sin edge"

    def test_la_primera_sesion_arranca_vacia_y_no_es_un_error(self, tmp_path):
        m = load_team_memory("gpt", tmp_path)
        assert m.team_name == "gpt"
        assert m.total_sessions == 0 and not m.active_strategies

    def test_cada_equipo_tiene_la_suya(self, tmp_path):
        """Sembrar la de uno con la de otro invalidaría la comparación."""
        save_team_memory(TeamMemory(team_name="kimi", total_sessions=5), tmp_path)
        assert load_team_memory("claude", tmp_path).total_sessions == 0


class TestLoQueLaSesionAporta:
    @pytest.fixture
    def entorno(self, monkeypatch):
        ideas = [_idea("idea A"), _idea("idea B")]
        monkeypatch.setattr(ses, "run_orchestrator", lambda *a, **k: type(
            "B", (), {"mode": "exploration", "focus_hint": "-"})())
        monkeypatch.setattr(ses, "run_researcher", lambda *a, **k: type(
            "R", (), {"ideas": ideas, "duplicates_dropped": 0, "similar_to_vetoed": 0,
                      "off_universe_dropped": 0, "web_ratio": 0.5,
                      "format_failures": 0})())
        return ses.TeamClients(*[object()] * 6)

    def _corre(self, monkeypatch, clientes, procesa, memoria):
        monkeypatch.setattr(ses, "_process_idea", procesa)
        return ses.run_session("kimi", 1, memoria, clientes, _Proveedor(), n_ideas=2)

    def test_una_aprobada_queda_en_la_memoria(self, monkeypatch, entorno):
        def procesa(idea, *a, n=1, total=1, **k):
            o = ses.StrategyOutcome(idea=idea, strategy_id=f"S{n}")
            o.approved = True
            o.approved_record = _aprobada(idea.name)
            return o

        memoria = TeamMemory(team_name="kimi")
        self._corre(monkeypatch, entorno, procesa, memoria)

        assert [s.name for s in memoria.active_strategies] == ["idea A", "idea B"]
        assert memoria.total_approved == 2

    def test_las_aprobadas_se_anotan_en_orden_de_idea(self, monkeypatch, entorno):
        """La memoria alimenta el prompt siguiente: su orden no puede depender
        de qué hilo termine antes (decisions/0035)."""
        def procesa(idea, *a, n=1, total=1, **k):
            time.sleep(0.04 if n == 1 else 0.0)
            o = ses.StrategyOutcome(idea=idea, strategy_id=f"S{n}")
            o.approved = True
            o.approved_record = _aprobada(idea.name)
            return o

        memoria = TeamMemory(team_name="kimi")
        self._corre(monkeypatch, entorno, procesa, memoria)
        assert [s.name for s in memoria.active_strategies] == ["idea A", "idea B"]

    def test_los_contadores_avanzan_entre_sesiones(self, monkeypatch, entorno):
        def procesa(idea, *a, n=1, total=1, **k):
            return ses.StrategyOutcome(idea=idea, strategy_id=f"S{n}")

        memoria = TeamMemory(team_name="kimi", total_sessions=4,
                             total_ideas_generated=40)
        self._corre(monkeypatch, entorno, procesa, memoria)

        assert memoria.total_sessions == 5
        assert memoria.total_ideas_generated == 42


class TestElCicloCompleto:
    def test_lo_de_una_sesion_llega_a_la_siguiente(self, tmp_path, monkeypatch):
        """La prueba que importa: guardar, cargar, y que esté."""
        m1 = load_team_memory("kimi", tmp_path)
        assert not m1.active_strategies

        m1.active_strategies.append(_aprobada("Donchian en oro"))
        m1.vetoed_strategies.append(VetoRecord(
            id="v1", strategy_name="Carry", strategy_type="carry",
            idea_signature="f2", scope={}, veto_reason="no supera los costes",
            veto_date=date.today(), challenger_verdict=None,
            auto_veto_triggered=True, session_number=1))
        m1.total_sessions = 1
        save_team_memory(m1, tmp_path)

        m2 = load_team_memory("kimi", tmp_path)
        assert m2.total_sessions == 1
        assert [s.name for s in m2.active_strategies] == ["Donchian en oro"]

        # Y la sesión 2 puede deduplicar contra lo ya evaluado, que es para lo
        # que la firma se guarda al aprobar.
        firmas = {s.idea_signature for s in m2.active_strategies} | {
            v.idea_signature for v in m2.vetoed_strategies}
        assert firmas == {"firma_Donchian en oro", "f2"}


class TestLaSesionEscribeLasReglasDeDiseno:
    """`design_rules` se leía en el prompt del Researcher desde el principio y
    no lo escribía nadie: la memoria guardaba los fracasos uno a uno y nadie
    los generalizaba (decisions/0056).

    Es la tercera pieza escrita y nunca conectada que señaló decisions/0049,
    así que lo que se fija aquí es la conexión, no el contenido.
    """

    @pytest.fixture
    def entorno(self, monkeypatch):
        ideas = [_idea("idea A"), _idea("idea B")]
        monkeypatch.setattr(ses, "run_orchestrator", lambda *a, **k: type(
            "B", (), {"mode": "exploration", "focus_hint": "-"})())
        monkeypatch.setattr(ses, "run_researcher", lambda *a, **k: type(
            "R", (), {"ideas": ideas, "duplicates_dropped": 0, "similar_to_vetoed": 0,
                      "off_universe_dropped": 0, "web_ratio": 0.5,
                      "format_failures": 0})())

    def _caida(self, idea, *a, **k):
        o = ses.StrategyOutcome(idea=idea, strategy_id="MEAN_eurusd_4h_abcd1234")
        o.dropped_at, o.reason = ses.DROPPED_AT_OPTIMIZER, "entorno frágil"
        o.n_trades_is = 60
        return o

    def test_una_sesion_con_aprendiz_deja_reglas_en_la_memoria(
            self, entorno, monkeypatch):
        import json

        llamado = {}

        def falso(casos, memoria, llm, n, n_reglas=3, trace=lambda _: None):
            llamado["casos"] = casos
            from team_agent.schemas.memory import DesignRule
            return [DesignRule(kind="sterile", pattern="reversión en eurusd 4h sin ventaja",
                               scope={"symbol": "eurusd", "timeframe": "4h"},
                               n_support=2, session_added=n)]

        monkeypatch.setattr(ses, "run_aprendiz", falso)
        monkeypatch.setattr(ses, "_process_idea", self._caida)

        memoria = TeamMemory(team_name="kimi")
        clientes = ses.TeamClients(*[object()] * 6, aprendiz=object())
        ses.run_session("kimi", 7, memoria, clientes, _Proveedor(), n_ideas=2)

        assert len(memoria.design_rules) == 1
        assert memoria.design_rules[0].session_added == 7
        assert len(llamado["casos"]) == 2, "las dos caídas tienen que llegarle"

    def test_sin_cliente_de_aprendiz_la_sesion_corre_igual(self, entorno, monkeypatch):
        """El rol es opcional: un equipo sin él no debe romperse."""
        monkeypatch.setattr(ses, "_process_idea", self._caida)
        memoria = TeamMemory(team_name="kimi")
        ses.run_session("kimi", 1, memoria, ses.TeamClients(*[object()] * 6),
                        _Proveedor(), n_ideas=2)
        assert memoria.design_rules == []

    def test_el_contraste_se_cuenta_contra_las_aprobadas_de_esta_sesion(
            self, entorno, monkeypatch):
        """Va después de anotar las aprobadas: una regla que habría vetado lo
        aprobado hoy tiene que salir ya marcada."""
        from team_agent.agents.aprendiz import contrastar

        def aprueba(idea, *a, **k):
            o = ses.StrategyOutcome(idea=idea, strategy_id="MOME_xauusd_1h_abcd1234")
            o.approved = True
            o.approved_record = _aprobada(idea.name)
            return o

        vistas = {}

        def falso(casos, memoria, llm, n, n_reglas=3, trace=lambda _: None):
            from team_agent.schemas.memory import DesignRule
            vistas["aprobadas"] = len(memoria.active_strategies)
            return contrastar([DesignRule(
                kind="sterile", pattern="nada funciona en xauusd 1h",
                scope={"symbol": "xauusd", "timeframe": "1h"}, session_added=n)],
                memoria, casos)

        monkeypatch.setattr(ses, "run_aprendiz", falso)
        monkeypatch.setattr(ses, "_process_idea", aprueba)

        memoria = TeamMemory(team_name="kimi")
        clientes = ses.TeamClients(*[object()] * 6, aprendiz=object())
        ses.run_session("kimi", 3, memoria, clientes, _Proveedor(), n_ideas=2)

        assert vistas["aprobadas"] == 2, "el aprendiz corre con la base ya actualizada"
        assert memoria.design_rules[0].refuted_by_own_base


class TestUnFalloAlCerrarNoTumbaLaSesion:
    """El mejorador y el aprendiz son añadidos, no el propósito de la sesión.

    En la sesión 7 del piloto un error transitorio del CLI dentro del mejorador
    se llevó por delante el cierre: las veinte ideas quedaron procesadas y
    persistidas pero sin fila de sesión, y sin reglas (decisions/0073).
    """

    @pytest.fixture
    def entorno(self, monkeypatch):
        ideas = [_idea("A"), _idea("B"), _idea("C"), _idea("D"), _idea("E")]
        monkeypatch.setattr(ses, "run_orchestrator", lambda *a, **k: type(
            "B", (), {"mode": "exploration", "focus_hint": "-"})())
        monkeypatch.setattr(ses, "run_researcher", lambda *a, **k: type(
            "R", (), {"ideas": ideas, "duplicates_dropped": 0, "similar_to_vetoed": 0,
                      "off_universe_dropped": 0, "web_ratio": 0.5,
                      "format_failures": 0})())

    def _caida(self, idea, *a, **k):
        o = ses.StrategyOutcome(idea=idea, strategy_id="MEAN_eurusd_4h_abcd1234")
        o.dropped_at, o.reason = ses.DROPPED_AT_OPTIMIZER, "entorno frágil"
        o.n_trades_is = 60
        return o

    def _revienta(self, *a, **k):
        raise RuntimeError("el CLI salió con código 1")

    def test_si_revienta_el_mejorador_la_sesion_termina(self, entorno, monkeypatch):
        monkeypatch.setattr(ses, "run_mejorador", self._revienta)
        monkeypatch.setattr(ses, "_process_idea", self._caida)
        memoria = TeamMemory(team_name="kimi")
        r = ses.run_session("kimi", 7, memoria,
                            ses.TeamClients(*[object()] * 6, mejorador=object()),
                            _Proveedor(), n_ideas=5)
        assert len(r.outcomes) == 5, "lo ya procesado no se pierde"
        assert memoria.total_sessions == 1, "la sesión llega a contarse"

    def test_si_revienta_el_aprendiz_la_sesion_termina(self, entorno, monkeypatch):
        monkeypatch.setattr(ses, "run_aprendiz", self._revienta)
        monkeypatch.setattr(ses, "_process_idea", self._caida)
        memoria = TeamMemory(team_name="kimi")
        r = ses.run_session("kimi", 7, memoria,
                            ses.TeamClients(*[object()] * 6, aprendiz=object()),
                            _Proveedor(), n_ideas=5)
        assert len(r.outcomes) == 5
        assert memoria.total_sessions == 1
        assert memoria.design_rules == []

    def test_los_vetos_se_anotan_aunque_el_mejorador_reviente(
            self, entorno, monkeypatch):
        """El fallo ocurre antes de anotar la memoria: si se propagara, los
        vetos de esta sesión no llegarían a la siguiente."""
        from datetime import date

        def con_veto(idea, *a, **k):
            o = self._caida(idea)
            o.veto_record = VetoRecord(
                id=o.strategy_id, strategy_name=idea.name, strategy_type=idea.type,
                idea_signature="f", scope={"symbol": "eurusd"}, veto_reason="x",
                veto_date=date.today(), auto_veto_triggered=True, session_number=7)
            return o

        monkeypatch.setattr(ses, "run_mejorador", self._revienta)
        monkeypatch.setattr(ses, "_process_idea", con_veto)
        memoria = TeamMemory(team_name="kimi")
        ses.run_session("kimi", 7, memoria,
                        ses.TeamClients(*[object()] * 6, mejorador=object()),
                        _Proveedor(), n_ideas=5)
        assert len(memoria.vetoed_strategies) == 5


class TestElPortfolioSeRehaceAlCerrar:
    """El Portfolio Creator era un `NotImplementedError` y nadie lo llamaba,
    así que `portfolio_sharpe_rolling` —que decide el modo del Orchestrator—
    valía siempre 0 (decisions/0068)."""

    @pytest.fixture
    def entorno(self, monkeypatch):
        ideas = [_idea("A"), _idea("B")]
        monkeypatch.setattr(ses, "run_orchestrator", lambda *a, **k: type(
            "B", (), {"mode": "exploration", "focus_hint": "-"})())
        monkeypatch.setattr(ses, "run_researcher", lambda *a, **k: type(
            "R", (), {"ideas": ideas, "duplicates_dropped": 0, "similar_to_vetoed": 0,
                      "off_universe_dropped": 0, "web_ratio": 0.5,
                      "format_failures": 0})())
        monkeypatch.setattr(ses, "_process_idea",
                            lambda idea, *a, **k: ses.StrategyOutcome(
                                idea=idea, strategy_id="X_eurusd_1h_abcd1234"))

    class _Store:
        """Devuelve series recuperables para las aprobadas que se le pidan."""

        def __init__(self, n):
            idx = pd.date_range("2022-01-01", periods=400, freq="h")
            rng = __import__("numpy").random.default_rng(0)
            self.series = {f"id_s{i}": pd.Series(rng.normal(0.0005, 0.01, 400), index=idx)
                           for i in range(n)}
            self.guardados = []

        def retornos_de(self, ids, fase="outsample"):
            return {k: v for k, v in self.series.items() if k in set(ids)}

        def record_ideas(self, *a, **k):
            pass

        def guardar_portfolio(self, r, **k):
            self.guardados.append(r)

    def _memoria(self, n):
        m = TeamMemory(team_name="kimi")
        m.active_strategies = [_aprobada(f"s{i}") for i in range(n)]
        return m

    def test_con_suficientes_aprobadas_se_reparte_y_se_guarda(self, entorno, monkeypatch):
        memoria = self._memoria(5)
        ses.run_session("kimi", 1, memoria, ses.TeamClients(*[object()] * 6),
                        _Proveedor(), n_ideas=2, store=self._Store(5))
        p = memoria.active_portfolio
        assert p.n_active == 5
        assert sum(p.weights.values()) == pytest.approx(1.0, abs=1e-6)
        assert p.portfolio_sharpe is not None
        assert p.last_rebalance is not None

    def test_con_menos_del_minimo_no_se_reparte(self, entorno, monkeypatch):
        """Con dos estrategias HRP no tiene grupos que formar."""
        memoria = self._memoria(2)
        ses.run_session("kimi", 1, memoria, ses.TeamClients(*[object()] * 6),
                        _Proveedor(), n_ideas=2, store=self._Store(2))
        assert memoria.active_portfolio.n_active == 0

    def test_un_fallo_al_repartir_no_tumba_la_sesion(self, entorno, monkeypatch):
        class Roto(self._Store):
            def retornos_de(self, ids, fase="outsample"):
                raise RuntimeError("parquet corrupto")

        memoria = self._memoria(5)
        r = ses.run_session("kimi", 1, memoria, ses.TeamClients(*[object()] * 6),
                            _Proveedor(), n_ideas=2, store=Roto(5))
        assert len(r.outcomes) == 2
        assert memoria.total_sessions == 1

    def test_la_sesion_persiste_el_reparto_y_no_solo_la_memoria(self, entorno):
        """La memoria guarda la foto vigente y se sobrescribe. Sin una fila por
        sesion no hay trayectoria del portfolio, que es el resultado primario
        del pre-registro (decisions/0076).

        El fallo que este test existe para atrapar es silencioso: la llamada a
        `guardar_portfolio` vive dentro del try/except que protege el reparto,
        asi que si desaparece nadie se entera.
        """
        memoria = self._memoria(5)
        store = self._Store(5)
        ses.run_session("kimi", 1, memoria, ses.TeamClients(*[object()] * 6),
                        _Proveedor(), n_ideas=2, store=store)
        assert len(store.guardados) == 1, "la sesion tiene que persistir el reparto"
        assert store.guardados[0].n_estrategias == 5
        assert store.guardados[0].sharpe == memoria.active_portfolio.portfolio_sharpe

    def test_sin_reparto_no_se_persiste_nada(self, entorno):
        """Por debajo del minimo no hay portfolio, y una fila vacia mentiria."""
        store = self._Store(2)
        ses.run_session("kimi", 1, self._memoria(2), ses.TeamClients(*[object()] * 6),
                        _Proveedor(), n_ideas=2, store=store)
        assert store.guardados == []

    def test_el_sharpe_del_conjunto_llega_al_orchestrator(self, entorno, monkeypatch):
        """Es lo que decide el modo exploración/explotación."""
        memoria = self._memoria(5)
        ses.run_session("kimi", 1, memoria, ses.TeamClients(*[object()] * 6),
                        _Proveedor(), n_ideas=2, store=self._Store(5))
        assert memoria.active_portfolio.portfolio_sharpe != 0.0


class _StoreConBase:
    """Lo mínimo de `SessionStore` que el cierre y el mapa usan: la conexión, el
    candado, la carpeta y el equipo. `record_ideas` no hace nada porque los
    tests sustituyen `_process_idea`."""

    def __init__(self, tmp_path, team="kimi"):
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        apply_schema(self.conn)
        self._lock = threading.Lock()
        self.dir = tmp_path
        self.team = team

    def record_ideas(self, *a, **k):
        pass

    def envio(self, strategy_id, session_num, status="VETOED", param_space="{}"):
        """Una fila de `strategies` como la dejaría una sesión anterior."""
        symbol, timeframe = strategy_id.split("_")[1:3]
        self.conn.execute(
            "INSERT INTO strategies (id, idea_id, team, session_num, name, symbol, timeframe,"
            " status, code_file, param_space, best_params, created_at, config_sha)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (strategy_id, "i", self.team, session_num, "n", symbol, timeframe, status,
             "f.py", param_space, "{}", "2026-01-01", "sha"))
        self.conn.commit()


def _caida_en(idea, strategy_id="MEAN_eurusd_4h_abcd1234"):
    o = ses.StrategyOutcome(idea=idea, strategy_id=strategy_id)
    o.dropped_at, o.reason = ses.DROPPED_AT_OPTIMIZER, "entorno frágil"
    o.n_trades_is = 60
    return o


class TestUnSoloCierre:
    """`cerrar_memoria` es el único cierre de memoria de los dos brazos
    (decisions/0149): anotar, recontrastar, generalizar y desalojar, en ese
    orden, y dejar el sidecar."""

    def _clientes(self):
        return ses.TeamClients(*[object()] * 6, aprendiz=object())

    def test_v2_admite_la_nueva_y_desaloja_la_dormida(self, tmp_path, monkeypatch):
        store = _StoreConBase(tmp_path)
        # El ámbito de las reglas vivas (eurusd) recibió un envío dentro de la
        # ventana; el de la dormida (ni225) no recibió ninguno.
        store.envio("MEAN_eurusd_4h_a1", session_num=40)
        memoria = TeamMemory(team_name="kimi")
        memoria.design_rules.append(DesignRule(
            kind="sterile", pattern="dormida en ni225", scope={"symbol": "ni225"},
            n_support=99, session_added=1))
        for i in range(DESIGN_RULES_MAX - 1):
            memoria.design_rules.append(DesignRule(
                kind="sterile", pattern=f"viva {i}", scope={"symbol": "eurusd"},
                n_support=2, session_added=i + 2))
        nueva = DesignRule(kind="sterile", pattern="nueva en eurusd 4h",
                           scope={"symbol": "eurusd", "timeframe": "4h"},
                           n_support=1, session_added=41)
        monkeypatch.setattr(ses, "run_aprendiz", lambda *a, **k: [nueva])

        cierre = ses.cerrar_memoria([_caida_en(_idea("A"))], memoria, self._clientes(), 41,
                                    "v2", store, ses.log, terreno="MAPA DEL TERRENO (x)")

        assert cierre.propuestas == [nueva] and cierre.admitidas == [nueva]
        assert [(r.pattern, m) for r, m in cierre.desalojadas] == [("dormida en ni225", "dormida")]
        assert cierre.reglas_en_memoria == DESIGN_RULES_MAX
        sidecar = json.loads((tmp_path / "memory" / "v2" / "kimi_s041.json")
                             .read_text(encoding="utf-8"))
        assert sidecar["memory_mode"] == "v2"
        assert sidecar["terreno"].startswith("MAPA DEL TERRENO")
        assert [r["pattern"] for r in sidecar["admitidas"]] == ["nueva en eurusd 4h"]
        assert sidecar["desalojadas"][0]["motivo"] == "dormida"

    def test_v2_recontrasta_antes_de_desalojar(self, tmp_path, monkeypatch):
        """Una regla que las aprobadas de hoy desmienten tiene que llegar al
        desalojo con su `n_contradict` al día, no con el de su nacimiento."""
        store = _StoreConBase(tmp_path)
        memoria = TeamMemory(team_name="kimi")
        memoria.design_rules.append(DesignRule(
            kind="sterile", pattern="nada en xauusd 1h",
            scope={"symbol": "xauusd", "timeframe": "1h"}, n_support=3, session_added=1))
        memoria.active_strategies.append(_aprobada("previa"))
        monkeypatch.setattr(ses, "run_aprendiz", lambda *a, **k: [])
        ses.cerrar_memoria([], memoria, self._clientes(), 9, "v2", store, ses.log)
        assert memoria.design_rules[0].n_contradict == 1

    def test_completa_conserva_el_criterio_v1_y_tambien_deja_sidecar(
            self, tmp_path, monkeypatch):
        store = _StoreConBase(tmp_path)
        memoria = TeamMemory(team_name="kimi")
        for i in range(DESIGN_RULES_MAX):
            memoria.design_rules.append(DesignRule(
                kind="sterile", pattern=f"vieja {i}", scope={"symbol": "eurusd"},
                n_support=50, session_added=i + 1))
        debil = DesignRule(kind="sterile", pattern="debil", scope={"symbol": "eurusd"},
                           n_support=1, session_added=41)
        recibido = {}

        def aprendiz(casos, memoria, llm, n, n_reglas=3, trace=lambda _: None):
            """Firma de siempre, SIN `terreno`: en completa no se le pasa."""
            recibido["llamado"] = True
            return [debil]

        monkeypatch.setattr(ses, "run_aprendiz", aprendiz)
        cierre = ses.cerrar_memoria([_caida_en(_idea("A"))], memoria, self._clientes(), 41,
                                    "completa", store, ses.log, terreno="MAPA DEL TERRENO (x)")

        assert recibido == {"llamado": True}
        assert cierre.propuestas == [debil]
        assert cierre.admitidas == [] and cierre.desalojadas == []
        sidecar = json.loads((tmp_path / "memory" / "v2" / "kimi_s041.json")
                             .read_text(encoding="utf-8"))
        assert sidecar["memory_mode"] == "completa"
        assert sidecar["terreno"] is None, "completa no ve el terreno, y el sidecar no miente"

    def test_un_fallo_del_sidecar_no_tumba_el_cierre(self, tmp_path, monkeypatch):
        archivo = tmp_path / "no-es-carpeta"
        archivo.write_text("x", encoding="utf-8")
        store = _StoreConBase(archivo)
        monkeypatch.setattr(ses, "run_aprendiz", lambda *a, **k: [])
        memoria = TeamMemory(team_name="kimi")
        cierre = ses.cerrar_memoria([_caida_en(_idea("A"))], memoria, self._clientes(), 3,
                                    "v2", store, ses.log)
        assert cierre.reglas_en_memoria == 0

    def test_sin_store_no_hay_sidecar_ni_cobertura(self, monkeypatch):
        """Los tests del grafo corren sin base: el cierre tiene que funcionar
        igual, con todas las reglas contando como vivas."""
        monkeypatch.setattr(ses, "run_aprendiz", lambda *a, **k: [])
        memoria = TeamMemory(team_name="kimi")
        cierre = ses.cerrar_memoria([_caida_en(_idea("A"))], memoria, self._clientes(), 3,
                                    "v2", None, ses.log)
        assert cierre.dormidas_vigentes == 0
        assert len(memoria.vetoed_strategies) == 0  # `_caida_en` no trae veto_record

    @pytest.mark.parametrize("rompe", ["recontrastar", "cobertura"])
    def test_un_fallo_al_recontrastar_o_medir_cobertura_no_tumba_el_cierre(
            self, tmp_path, monkeypatch, rompe):
        """decisions/0073: si `recontrastar` o la cobertura revientan, se
        registra y el cierre sigue con todas las reglas contando como vivas."""
        store = _StoreConBase(tmp_path)

        def revienta(*a, **k):
            raise RuntimeError("base rota")

        if rompe == "recontrastar":
            monkeypatch.setattr(TeamMemory, "recontrastar", revienta)
        else:
            monkeypatch.setattr(ses, "cobertura_por_ambito", revienta)
        memoria = TeamMemory(team_name="kimi")
        memoria.design_rules.append(DesignRule(
            kind="sterile", pattern="dormida en ni225", scope={"symbol": "ni225"},
            n_support=9, session_added=1))
        nueva = DesignRule(kind="sterile", pattern="nueva en eurusd 4h",
                           scope={"symbol": "eurusd", "timeframe": "4h"},
                           n_support=1, session_added=41)
        monkeypatch.setattr(ses, "run_aprendiz", lambda *a, **k: [nueva])

        cierre = ses.cerrar_memoria([_caida_en(_idea("A"))], memoria, self._clientes(), 41,
                                    "v2", store, ses.log)

        assert cierre.admitidas == [nueva]
        assert cierre.dormidas_vigentes == 0, "sin cobertura medible, todas cuentan como vivas"
        assert (tmp_path / "memory" / "v2" / "kimi_s041.json").exists()


class TestLasReglasCandidatasDelForense:
    """La Parte C hace que el Forense de la mesa proponga hipótesis de regla.
    Llegan al Aprendiz como contexto y nunca entran solas en la memoria."""

    CANDIDATA = {"pattern": "CANDIDATA-DEL-FORENSE: la reversión en eurusd 4h no paga el spread",
                 "scope": {"symbol": "eurusd", "timeframe": "4h"}}

    def _clientes(self):
        return ses.TeamClients(*[object()] * 6, aprendiz=object())

    def test_llegan_al_aprendiz_pero_solo_entra_lo_que_el_devuelve(self, monkeypatch):
        recibido = {}
        propia = DesignRule(kind="sterile", pattern="LA-DEL-APRENDIZ",
                            scope={"symbol": "eurusd", "timeframe": "4h"},
                            n_support=1, session_added=3)

        def aprendiz(casos, memoria, llm, n, n_reglas=3, trace=lambda _: None, **k):
            recibido.update(k)
            return [propia]

        monkeypatch.setattr(ses, "run_aprendiz", aprendiz)
        memoria = TeamMemory(team_name="kimi")
        cierre = ses.cerrar_memoria([_caida_en(_idea("A"))], memoria, self._clientes(), 3,
                                    "v2", None, ses.log, reglas_candidatas=[self.CANDIDATA])
        assert recibido["candidatas"] == [self.CANDIDATA]
        assert [r.pattern for r in memoria.design_rules] == ["LA-DEL-APRENDIZ"]
        assert [r.pattern for r in cierre.propuestas] == ["LA-DEL-APRENDIZ"]

    def test_un_aprendiz_que_no_devuelve_nada_no_deja_entrar_a_la_candidata(self, monkeypatch):
        monkeypatch.setattr(ses, "run_aprendiz", lambda *a, **k: [])
        memoria = TeamMemory(team_name="kimi")
        ses.cerrar_memoria([_caida_en(_idea("A"))], memoria, self._clientes(), 3,
                           "v2", None, ses.log, reglas_candidatas=[self.CANDIDATA])
        assert memoria.design_rules == []

    @pytest.mark.parametrize("candidatas", [None, []])
    def test_sin_candidatas_la_llamada_es_la_de_siempre(self, monkeypatch, candidatas):
        """El control pasa `None`: el Aprendiz no recibe el parámetro y su
        prompt no cambia (los dobles v1 ni lo conocen)."""
        recibido = {}

        def aprendiz(casos, memoria, llm, n, n_reglas=3, trace=lambda _: None, **k):
            recibido.update(k)
            return []

        monkeypatch.setattr(ses, "run_aprendiz", aprendiz)
        ses.cerrar_memoria([_caida_en(_idea("A"))], TeamMemory(team_name="kimi"),
                           self._clientes(), 3, "completa", None, ses.log,
                           reglas_candidatas=candidatas)
        assert recibido == {}

    def test_un_brazo_que_no_aprende_no_llama_al_aprendiz(self, monkeypatch):
        llamado = []
        monkeypatch.setattr(ses, "run_aprendiz", lambda *a, **k: llamado.append(1) or [])
        ses.cerrar_memoria([_caida_en(_idea("A"))], TeamMemory(team_name="kimi"),
                           self._clientes(), 3, "solo_terreno", None, ses.log,
                           reglas_candidatas=[self.CANDIDATA])
        assert llamado == []

    def test_el_control_no_las_pasa(self, monkeypatch):
        """`run_session` llama al cierre sin candidatas: el prompt del Aprendiz
        del control queda byte a byte igual."""
        visto = {}
        original = ses.cerrar_memoria

        def espia(*a, **k):
            visto.update(k)
            return original(*a, **k)

        monkeypatch.setattr(ses, "cerrar_memoria", espia)
        monkeypatch.setattr(ses, "run_orchestrator", lambda *a, **k: type(
            "B", (), {"mode": "exploration", "focus_hint": "-"})())
        monkeypatch.setattr(ses, "run_researcher", lambda *a, **k: type(
            "R", (), {"ideas": [_idea("A")], "duplicates_dropped": 0, "similar_to_vetoed": 0,
                      "off_universe_dropped": 0, "web_ratio": 0.5, "format_failures": 0})())
        monkeypatch.setattr(ses, "_process_idea", lambda idea, *a, **k: _caida_en(idea))
        ses.run_session("kimi", 1, TeamMemory(team_name="kimi"),
                        ses.TeamClients(*[object()] * 6), _Proveedor(), n_ideas=1)
        assert visto.get("reglas_candidatas") is None


class TestElMapaLlegaAQuienPropone:
    """El mapa se calcula una vez por sesión y lo reciben el Researcher y el
    Aprendiz, solo en los brazos que lo ven (decisions/0148)."""

    @pytest.fixture
    def entorno(self, monkeypatch):
        ideas = [_idea("idea A"), _idea("idea B")]
        recibido = {}

        def researcher(*a, **k):
            recibido["researcher"] = k
            return type("R", (), {"ideas": ideas, "duplicates_dropped": 0,
                                  "similar_to_vetoed": 0, "off_universe_dropped": 0,
                                  "web_ratio": 0.5, "format_failures": 0})()

        def aprendiz(casos, memoria, llm, n, n_reglas=3, trace=lambda _: None, **k):
            recibido["aprendiz"] = k
            return []

        monkeypatch.setattr(ses, "run_orchestrator", lambda *a, **k: type(
            "B", (), {"mode": "exploration", "focus_hint": "-"})())
        monkeypatch.setattr(ses, "run_researcher", researcher)
        monkeypatch.setattr(ses, "run_aprendiz", aprendiz)
        monkeypatch.setattr(ses, "_process_idea", lambda idea, *a, **k: _caida_en(idea))
        return recibido

    def _corre(self, tmp_path, modo):
        store = _StoreConBase(tmp_path)
        store.envio("MEAN_eurusd_4h_previa", session_num=3)
        # Una fila de la sesión en curso: no puede aparecer en lo que ella ve.
        store.envio("TREN_xauusd_4h_encurso", session_num=5)
        ses.run_session("kimi", 5, TeamMemory(team_name="kimi"),
                        ses.TeamClients(*[object()] * 6, aprendiz=object()),
                        _Proveedor(), n_ideas=2, store=store, modo_memoria=modo)
        return json.loads((tmp_path / "memory" / "v2" / "kimi_s005.json")
                          .read_text(encoding="utf-8"))

    def test_v2_el_researcher_y_el_aprendiz_reciben_el_mapa(self, entorno, tmp_path):
        sidecar = self._corre(tmp_path, "v2")
        terreno = entorno["researcher"]["terreno"]
        assert terreno.startswith("MAPA DEL TERRENO")
        assert "hasta la sesión 4" in terreno
        # Lo de la sesión 3 está (familia `reversion`); lo que envía la sesión
        # en curso (TREN, familia `tendencia`) no. Las capas del bloque solo
        # nombran familias que el mapa contiene, así que si la fila de la
        # sesión 5 entrara, `tendencia` aparecería (ruling H3).
        assert "reversion" in terreno
        assert "tendencia" not in terreno, \
            "lo que envía la sesión en curso no entra en su propio mapa"
        assert entorno["aprendiz"]["terreno"] == terreno
        assert sidecar["terreno"] == terreno

    def test_completa_no_recibe_nada_ni_consulta_el_mapa(self, entorno, tmp_path,
                                                          monkeypatch):
        def revienta(*a, **k):
            raise AssertionError("completa no consulta el mapa de terreno")

        monkeypatch.setattr("team_agent.agents.terreno.mapa_de_terreno", revienta)
        sidecar = self._corre(tmp_path, "completa")
        assert entorno["researcher"]["terreno"] is None
        assert "terreno" not in entorno["aprendiz"]
        assert sidecar["terreno"] is None and sidecar["memory_mode"] == "completa"


def test_v2_un_fallo_del_mapa_no_tumba_la_sesion_del_control(tmp_path, monkeypatch, caplog):
    """decisions/0073: el mapa revienta, se registra y la sesión sigue sin él."""
    import logging

    def revienta(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("team_agent.agents.terreno.mapa_de_terreno", revienta)
    monkeypatch.setattr(logging.getLogger("team_agent"), "propagate", True)
    caplog.set_level(logging.ERROR, logger="team_agent")
    recibido = {}
    ideas = [_idea("idea A"), _idea("idea B")]

    def researcher(*a, **k):
        recibido["researcher"] = k
        return type("R", (), {"ideas": ideas, "duplicates_dropped": 0,
                              "similar_to_vetoed": 0, "off_universe_dropped": 0,
                              "web_ratio": 0.5, "format_failures": 0})()

    monkeypatch.setattr(ses, "run_orchestrator", lambda *a, **k: type(
        "B", (), {"mode": "exploration", "focus_hint": "-"})())
    monkeypatch.setattr(ses, "run_researcher", researcher)
    monkeypatch.setattr(ses, "run_aprendiz", lambda *a, **k: [])
    monkeypatch.setattr(ses, "_process_idea", lambda idea, *a, **k: _caida_en(idea))
    store = _StoreConBase(tmp_path)
    store.envio("MEAN_eurusd_4h_previa", session_num=3)

    result = ses.run_session("kimi", 5, TeamMemory(team_name="kimi"),
                             ses.TeamClients(*[object()] * 6, aprendiz=object()),
                             _Proveedor(), n_ideas=2, store=store, modo_memoria="v2")

    assert result.ideas_generated == 2
    assert recibido["researcher"]["terreno"] is None
    assert "database is locked" in caplog.text
    sidecar = json.loads((tmp_path / "memory" / "v2" / "kimi_s005.json")
                         .read_text(encoding="utf-8"))
    assert sidecar["terreno"] is None


class TestElMejoradorRecibeLaMemoria:
    """Solo en v2 (decisions/0150); en completa la llamada es la de siempre."""

    @pytest.fixture
    def entorno(self, monkeypatch):
        ideas = [_idea(x) for x in "ABCDE"]
        recibido = {}

        def mejorador(diagnosticos, llm, **k):
            recibido.update(k, diagnosticos=diagnosticos)
            return type("M", (), {"ok": False, "value": None})()

        monkeypatch.setattr(ses, "run_orchestrator", lambda *a, **k: type(
            "B", (), {"mode": "exploration", "focus_hint": "-"})())
        monkeypatch.setattr(ses, "run_researcher", lambda *a, **k: type(
            "R", (), {"ideas": ideas, "duplicates_dropped": 0, "similar_to_vetoed": 0,
                      "off_universe_dropped": 0, "web_ratio": 0.5, "format_failures": 0})())
        monkeypatch.setattr(ses, "run_mejorador", mejorador)
        monkeypatch.setattr(ses, "_process_idea", lambda idea, *a, **k: _caida_en(idea))
        return recibido

    def _corre(self, tmp_path, modo):
        store = _StoreConBase(tmp_path)
        store.envio("MEAN_eurusd_4h_previa", session_num=3)
        memoria = TeamMemory(team_name="kimi")
        memoria.design_rules.append(DesignRule(kind="sterile", pattern="REGLA-EURUSD",
                                               scope={"symbol": "eurusd"}, session_added=1))
        ses.run_session("kimi", 5, memoria,
                        ses.TeamClients(*[object()] * 6, mejorador=object()),
                        _Proveedor(), n_ideas=5, store=store, modo_memoria=modo)

    def test_v2_le_llegan_las_reglas_y_el_terreno(self, entorno, tmp_path):
        self._corre(tmp_path, "v2")
        assert [r.pattern for r in entorno["reglas"]] == ["REGLA-EURUSD"]
        assert entorno["terreno"].startswith("MAPA DEL TERRENO")
        assert entorno["diagnosticos"][0].symbol == "eurusd"

    def test_completa_no_le_llega_nada(self, entorno, tmp_path):
        self._corre(tmp_path, "completa")
        assert entorno["reglas"] is None and entorno["terreno"] is None
