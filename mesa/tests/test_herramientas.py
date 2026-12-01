"""Las tres herramientas: qué ven, qué no ven y qué gastan."""
import re
import threading
from datetime import date

import numpy as np
import pandas as pd
import pytest

from mesa.contexto import ContextoMesa
from mesa import herramientas as h
from team_agent.graph.session import DROPPED_AT_GATES, StrategyOutcome
from team_agent.schemas.memory import ApprovedStrategy, DesignRule, TeamMemory, VetoRecord
from team_agent.schemas.strategy import StrategyIdea

IDEA = {
    "name": "Reversión simple", "source": "self-generated", "type": "mean_reversion",
    "rationale": "vuelve a la media", "entry_condition": "precio bajo la media",
    "exit_condition": "precio sobre la media", "instruments": ["xauusd"], "timeframe": "1h",
    "risk_profile": "moderate", "regime_fit": ["sideways"], "param_hints": {},
}


def _memoria():
    m = TeamMemory(team_name="claude-mesa")
    m.vetoed_strategies.append(VetoRecord(
        id="v1", strategy_name="Cruce lento", strategy_type="momentum",
        scope={"symbol": "ndx", "timeframe": "4h"},
        veto_reason="no opera lo suficiente; DSR 0.0431", veto_date=date.today(),
        auto_veto_triggered=True, session_number=1))
    m.active_strategies.append(ApprovedStrategy(
        id="s1", name="NOMBRE_SECRETO", source="self-generated", type="mean_reversion",
        idea_signature="f", symbol="xauusd", timeframe="1h", code="", best_params={},
        insample_sharpe=1.0, outsample_sharpe=2.5, sharpe_ratio=2.5, sortino_ratio=1.0,
        max_drawdown=-0.1, n_trades_is=60, n_trades_oos=60, approved_date=date.today(),
        status="ACTIVE"))
    m.design_rules.append(DesignRule(kind="sterile", pattern="en 4h los cruces lentos no operan",
                                     scope={"timeframe": "4h"}, session_added=1))
    return m


def _ctx(presupuesto=3, modo="completa", store=None):
    return ContextoMesa(datos=None, clients=None, memory=_memoria(), store=store,
                        team="claude-mesa", session_number=2, presupuesto=presupuesto,
                        modo_memoria=modo, modo_debate="una_pasada", modo_stop="sin_stop",
                        market_regime=None, evaluadas=set())


def _mapa():
    from team_agent.agents.terreno import Celda, MapaTerreno

    return MapaTerreno("claude-mesa", 1, (
        Celda("tendencia", "4h", "ndx", 20, 3, 2, 9, 6),
        Celda("reversion", "1h", "xauusd", 12, 2, 1, 5, 4),
        Celda("reversion", "1h", "eurusd", 8, 0, 2, 3, 3)))


def _ctx_con_terreno(modo="v2"):
    from team_agent.agents.terreno import describir_terreno

    c = _ctx(modo=modo)
    c.terreno = _mapa()
    c.terreno_texto = describir_terreno(c.terreno)
    return c


class TestConsultarMemoria:
    def test_vetos_saneados_reglas_y_resumen_sin_nombres_de_aprobadas(self):
        m = h.consultar_memoria(_ctx())
        texto = m.model_dump_json()
        assert "NOMBRE_SECRETO" not in texto and "2.5" not in texto
        assert "0.0431" not in texto
        assert m.vetos[0].motivo.startswith("no opera lo suficiente")
        assert "descartada en la evaluación" in m.vetos[0].motivo
        assert m.reglas == ["en 4h los cruces lentos no operan"]
        assert "Activas: 1" in m.resumen

    def test_sin_memoria_no_ve_vetos_ni_reglas(self):
        m = h.consultar_memoria(_ctx(modo="sin_memoria"))
        assert m.vetos == [] and m.reglas == []

    def test_solo_vetos(self):
        m = h.consultar_memoria(_ctx(modo="solo_vetos"))
        assert len(m.vetos) == 1 and m.reglas == []


class TestElTerrenoEnLaMemoria:
    def test_v2_lo_trae_y_las_guardas_siguen_en_pie(self):
        m = h.consultar_memoria(_ctx_con_terreno())
        assert m.terreno.startswith("MAPA DEL TERRENO")
        texto = m.model_dump_json()
        assert "NOMBRE_SECRETO" not in texto and "2.5" not in texto
        assert "0.0431" not in texto

    def test_completa_no_lo_trae_aunque_este_calculado(self):
        assert h.consultar_memoria(_ctx_con_terreno(modo="completa")).terreno == ""

    def test_solo_terreno_ve_el_mapa_y_nada_mas(self):
        m = h.consultar_memoria(_ctx_con_terreno(modo="solo_terreno"))
        assert m.terreno and m.vetos == [] and m.reglas == []


class TestConsultarVecindario:
    """decisions/0150: lo que el equipo ya sabe de un ámbito, servido desde el
    mapa ya calculado."""

    def test_la_celda_y_su_marginal_en_enteros(self):
        v = h.consultar_vecindario(_ctx_con_terreno(), "XAUUSD", "1h", "mean_reversion")
        assert v.disponible
        assert (v.celda.envios, v.celda.aprobadas, v.celda.mueren_coder,
                v.celda.mueren_optimizador, v.celda.mueren_evaluacion) == (12, 2, 1, 5, 4)
        assert v.familia_en_timeframe.instrumento == "todos"
        assert (v.familia_en_timeframe.envios, v.familia_en_timeframe.aprobadas) == (20, 2)

    def test_reglas_y_vetos_son_los_del_ambito(self):
        v = h.consultar_vecindario(_ctx_con_terreno(), "ndx", "4h", "momentum")
        assert v.reglas == ["en 4h los cruces lentos no operan"]
        assert [x.nombre for x in v.vetos] == ["Cruce lento"]
        assert "descartada en la evaluación" in v.vetos[0].motivo
        otro = h.consultar_vecindario(_ctx_con_terreno(), "xauusd", "1h", "momentum")
        assert otro.reglas == [] and otro.vetos == []

    def test_solo_los_ultimos_cinco_vetos_del_ambito(self):
        c = _ctx_con_terreno()
        for i in range(7):
            c.memory.vetoed_strategies.append(VetoRecord(
                id=f"x{i}", strategy_name=f"V{i}", strategy_type="momentum",
                scope={"symbol": "ndx", "timeframe": "4h"}, veto_reason="no se disparó",
                veto_date=date.today(), session_number=1))
        v = h.consultar_vecindario(c, "ndx", "4h", "momentum")
        assert [x.nombre for x in v.vetos] == ["V2", "V3", "V4", "V5", "V6"]

    def test_una_celda_nunca_probada_vuelve_vacia_pero_disponible(self):
        v = h.consultar_vecindario(_ctx_con_terreno(), "gdaxi", "15min", "breakout")
        assert v.disponible and v.celda is None and v.familia_en_timeframe is None

    def test_respeta_el_brazo(self):
        completa = h.consultar_vecindario(_ctx_con_terreno(modo="completa"), "ndx", "4h", "x")
        assert not completa.disponible and completa.celda is None
        assert completa.reglas and completa.vetos
        sin = h.consultar_vecindario(_ctx_con_terreno(modo="sin_memoria"), "ndx", "4h", "x")
        assert sin.reglas == [] and sin.vetos == [] and not sin.disponible
        solo = h.consultar_vecindario(_ctx_con_terreno(modo="solo_terreno"),
                                      "ndx", "4h", "tendencia")
        assert solo.disponible and solo.celda.envios == 20
        assert solo.reglas == [] and solo.vetos == []

    def test_no_consulta_la_base(self):
        c = _ctx_con_terreno()
        c.store = object()  # cualquier `.conn` o `._lock` reventaría
        h.consultar_vecindario(c, "xauusd", "1h", "mean_reversion")

    def test_sin_fugas_y_solo_enteros(self):
        for args in (("xauusd", "1h", "mean_reversion"), ("ndx", "4h", "momentum")):
            texto = h.consultar_vecindario(_ctx_con_terreno(), *args).model_dump_json()
            assert "NOMBRE_SECRETO" not in texto and "2.5" not in texto
            assert "0.0431" not in texto
            assert re.search(r"\d\.\d", texto) is None, texto

    def test_un_par_casa_sus_vetos_en_cualquier_orden(self):
        """El par se compara en forma canónica de los dos lados."""
        c = _ctx_con_terreno()
        c.memory.vetoed_strategies = [VetoRecord(
            id="p1", strategy_name="Par", strategy_type="pairs",
            scope={"symbol": "GBPUSD-eurusd", "timeframe": "4h"}, veto_reason="no se disparó",
            veto_date=date.today(), session_number=1)]
        assert [x.nombre for x in h.consultar_vecindario(
            c, "eurusd-gbpusd", "4h", "pairs").vetos] == ["Par"]
        assert [x.nombre for x in h.consultar_vecindario(
            c, "gbpusd-eurusd", "4h", "pairs").vetos] == ["Par"]
        assert h.consultar_vecindario(c, "eurusd-usdjpy", "4h", "pairs").vetos == []

    def test_la_etiqueta_de_refutada_es_la_del_control(self):
        """La misma marca que ven el Researcher y el Mejorador."""
        c = _ctx_con_terreno()
        c.memory.design_rules[0].n_contradict = 1
        esperado = "[REFUTADA POR LA PROPIA BASE APROBADA] en 4h los cruces lentos no operan"
        assert h.consultar_memoria(c).reglas == [esperado]
        assert h.consultar_vecindario(c, "ndx", "4h", "momentum").reglas == [esperado]

    def test_oculta_el_texto_libre_del_juez_igual_que_consultar_memoria(self):
        """H2: `_veto_visible` es el mismo camino en las dos herramientas."""
        c = _ctx_con_terreno()
        c.memory.vetoed_strategies = [VetoRecord(
            id="v3", strategy_name="Libre", strategy_type="momentum",
            scope={"symbol": "ndx", "timeframe": "4h"},
            veto_reason="el Sharpe de evaluación cae a 0.12 y no opera lo suficiente",
            veto_date=date.today(), auto_veto_triggered=False, session_number=1)]
        v = h.consultar_vecindario(c, "ndx", "4h", "momentum")
        assert v.vetos[0].motivo == "descartada en la evaluación"


class _SplitSoloAjuste:
    def __init__(self, df):
        self.in_sample = df


class _DatosDeJuguete:
    """Igual que `Proveedor` de test_ficha.py: alcanza con `.get(symbol, tf)`."""

    def get(self, symbol, timeframe):
        idx = pd.date_range("2018-01-01", periods=24 * 60, freq="1h")
        idx = idx[idx.hour != 0]
        close = 100 + np.cumsum(np.random.default_rng(0).normal(0, 0.1, len(idx)))
        df = pd.DataFrame({"open": close, "high": close + 0.2, "low": close - 0.2,
                           "close": close, "volume": np.ones(len(idx))}, index=idx)
        return _SplitSoloAjuste(df)


class TestNingunBacktestFueraDelLaboratorio:
    def test_memoria_y_ficha_no_tocan_el_motor(self, monkeypatch):
        def revienta(*a, **k):
            raise AssertionError("backtest fuera del laboratorio")
        # `_process_idea` (team_agent/graph/session.py) importa estos nombres
        # uno por uno al cargar el módulo; parchear solo el módulo de origen
        # no intercepta esos bindings ya copiados, así que hay que parchear
        # los dos lugares.
        monkeypatch.setattr("team_agent.backtesting.engine.run_backtest", revienta)
        monkeypatch.setattr("team_agent.agents.optimizer.run_optimizer", revienta)
        monkeypatch.setattr("team_agent.graph.session.run_backtest", revienta)
        monkeypatch.setattr("team_agent.graph.session.run_pair_backtest", revienta)
        monkeypatch.setattr("team_agent.graph.session.run_optimizer", revienta)

        ctx = _ctx()
        ctx.datos = _DatosDeJuguete()
        h.consultar_memoria(ctx)
        h.ficha(ctx, "xauusd", "1h")
        h.fichas(ctx, [{"symbol": "xauusd", "timeframe": "4h"}])


class TestCacheDeFichas:
    """La ficha es determinista: en el humo se pidió la misma hasta 15 veces."""

    def test_la_ficha_se_calcula_una_vez(self, monkeypatch):
        llamadas = []
        real = h.ficha_instrumento
        monkeypatch.setattr(h, "ficha_instrumento",
                            lambda d, s, t: llamadas.append((s, t)) or real(d, s, t))
        ctx = _ctx()
        ctx.datos = _DatosDeJuguete()
        a = h.ficha(ctx, "xauusd", "1h")
        b = h.ficha(ctx, "XAUUSD", "1h")
        assert a == b and llamadas == [("xauusd", "1h")]
        assert ctx.n_fichas == 2 and ctx.n_fichas_en_cache == 1 and len(ctx.fichas) == 1

    def test_fichas_en_lote_con_un_error(self):
        class Datos(_DatosDeJuguete):
            def get(self, symbol, timeframe):
                if symbol == "btcusd":
                    raise KeyError("btcusd sin datos")
                return super().get(symbol, timeframe)

        ctx = _ctx()
        ctx.datos = Datos()
        r = h.fichas(ctx, [{"symbol": "xauusd", "timeframe": "1h"},
                           {"symbol": "btcusd", "timeframe": "1h"},
                           {"symbol": "xauusd", "timeframe": "1h"}])
        assert [f.symbol for f in r.fichas] == ["xauusd", "xauusd"]
        assert len(r.errores) == 1 and r.errores[0].startswith("btcusd 1h: KeyError")
        assert ctx.n_fichas == 3 and ctx.n_fichas_en_cache == 1


class TestEnviarAlLaboratorio:
    def test_idea_invalida_no_gasta(self):
        c = _ctx()
        r = h.enviar_al_laboratorio(c, {"name": "sin campos"})
        assert r.decision == "idea_invalida" and c.envios_usados == 0

    def test_iteracion_de_queda_en_el_contexto_y_en_el_sidecar(self, monkeypatch, tmp_path):
        from mesa import persistencia
        monkeypatch.setattr(h, "procesar_idea",
                            lambda idea, *a, **kw: StrategyOutcome(idea=idea, strategy_id=f"S{kw['n']}"))
        c = _ctx(presupuesto=2)
        c.experiment_dir = tmp_path
        h.enviar_al_laboratorio(c, IDEA)
        h.enviar_al_laboratorio(c, {**IDEA, "entry_condition": "otra"}, iteracion_de="S1")
        assert c.iteraciones == {2: "S1"}
        filas = persistencia.leer_sidecar(tmp_path, "claude-mesa", 2)
        assert [f["iteracion_de"] for f in filas] == [None, "S1"]

    def test_fuera_del_universo_no_gasta(self):
        c = _ctx()
        r = h.enviar_al_laboratorio(c, {**IDEA, "instruments": ["dogeusd"]})
        assert r.decision == "fuera_del_universo" and c.envios_usados == 0
        assert c.n_fuera_universo == 1

    def test_duplicada_no_gasta(self, monkeypatch):
        c = _ctx()
        from team_agent.agents.researcher import signature
        c.evaluadas.add(signature(StrategyIdea(**IDEA)))
        r = h.enviar_al_laboratorio(c, IDEA)
        assert r.decision == "duplicada" and c.envios_usados == 0
        assert c.n_duplicadas == 1

    def test_llama_al_laboratorio_y_sanea(self, monkeypatch):
        llamadas = []

        def falso(idea, datos, clients, memory, session_number, store, **kw):
            llamadas.append(kw["n"])
            o = StrategyOutcome(idea=idea, strategy_id="MEAN_xauusd_1h_abc", n_trades_is=70, n_trades_oos=9999)
            o.dropped_at, o.reason = DROPPED_AT_GATES, "monkey p=0.61"
            return o
        monkeypatch.setattr(h, "procesar_idea", falso)
        c = _ctx(presupuesto=2)
        r = h.enviar_al_laboratorio(c, IDEA)
        assert r.decision == "vetada" and r.motivo == "descartada en la evaluación"
        assert "9999" not in r.model_dump_json()
        assert r.envios_restantes == 1 and llamadas == [1]
        assert c.outcomes[0].strategy_id == "MEAN_xauusd_1h_abc"
        # la segunda vez es duplicada: la firma quedó en `evaluadas`
        assert h.enviar_al_laboratorio(c, IDEA).decision == "duplicada"

    def test_presupuesto_agotado_no_llama(self, monkeypatch):
        from team_agent.agents.researcher import signature
        monkeypatch.setattr(h, "procesar_idea", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no")))
        c = _ctx(presupuesto=0)
        r = h.enviar_al_laboratorio(c, IDEA)
        assert r.decision == "presupuesto_agotado" and r.envios_restantes == 0
        # No gastó envío: un reenvío no debe verse como "duplicada".
        assert signature(StrategyIdea(**IDEA)) not in c.evaluadas

    def test_un_error_del_laboratorio_no_revienta_la_herramienta(self, monkeypatch):
        def falla(*a, **k):
            raise KeyError("sharpe_oos 7777")
        monkeypatch.setattr(h, "procesar_idea", falla)
        r = h.enviar_al_laboratorio(_ctx(), IDEA)
        assert r.decision == "error" and "7777" not in r.model_dump_json()

    def test_concurrencia_respeta_presupuesto_y_paralelismo(self, monkeypatch):
        import time
        activos, maximo, lock = [0], [0], threading.Lock()

        def lento(idea, *a, **kw):
            with lock:
                activos[0] += 1; maximo[0] = max(maximo[0], activos[0])
            time.sleep(0.05)
            with lock:
                activos[0] -= 1
            return StrategyOutcome(idea=idea, strategy_id=f"S_{kw['n']}")
        monkeypatch.setattr(h, "procesar_idea", lento)
        c = _ctx(presupuesto=5)
        ideas = [{**IDEA, "entry_condition": f"e{i}"} for i in range(8)]
        hilos = [threading.Thread(target=h.enviar_al_laboratorio, args=(c, i)) for i in ideas]
        for t in hilos: t.start()
        for t in hilos: t.join()
        assert c.envios_usados == 5 and len(c.outcomes) == 5
        assert maximo[0] <= 4
        assert [o.strategy_id for o in c.outcomes] == [f"S_{n}" for n in range(1, 6)]

    def test_no_envia_nada_mientras_la_sesion_cierra(self, monkeypatch):
        # Entre que el Líder termina y `_drenar` vuelve, una llamada tardía del
        # CLI no puede arrancar un envío nuevo: gastaría presupuesto sobre una
        # sesión que ya nadie va a esperar.
        monkeypatch.setattr(h, "procesar_idea",
                            lambda *a, **k: (_ for _ in ()).throw(AssertionError("no")))
        c = _ctx(presupuesto=5)
        c.cerrando = True
        r = h.enviar_al_laboratorio(c, IDEA)
        assert r.decision == "presupuesto_agotado" and r.motivo == "la sesión está cerrando"
        assert c.envios_usados == 0 and c.outcomes == []

    def test_el_outcome_y_el_sidecar_quedan_antes_de_soltar_el_semaforo(self, monkeypatch, tmp_path):
        # `_drenar` (mesa/sesion.py) espera tomando los cupos del semáforo: si
        # el outcome se registra después de soltarlo, la sesión puede cerrar
        # sin él y el envío se pierde.
        from mesa.config import ENVIOS_EN_PARALELO
        from mesa import persistencia
        monkeypatch.setattr(h, "procesar_idea",
                            lambda idea, *a, **kw: StrategyOutcome(idea=idea, strategy_id="S"))
        c = _ctx(presupuesto=1)
        c.experiment_dir = tmp_path
        libres = []

        def cupos_libres():
            tomados = 0
            while c.semaforo.acquire(blocking=False):
                tomados += 1
            for _ in range(tomados):
                c.semaforo.release()
            return tomados

        real = c.registrar_outcome
        c.registrar_outcome = lambda n, o: (libres.append(cupos_libres()), real(n, o))[1]
        sidecar_real = persistencia.escribir_sidecar
        monkeypatch.setattr(persistencia, "escribir_sidecar",
                            lambda *a, **k: (libres.append(cupos_libres()), sidecar_real(*a, **k))[1])

        h.enviar_al_laboratorio(c, IDEA)

        assert libres == [ENVIOS_EN_PARALELO - 1, ENVIOS_EN_PARALELO - 1]
        assert len(c.outcomes) == 1
        fila = persistencia.leer_sidecar(tmp_path, "claude-mesa", 2)[0]
        assert fila["n"] == 1 and fila["strategy_id"] == "S"

    def test_llama_al_laboratorio_y_sanea_sin_tocar_la_base(self, monkeypatch):
        def falso(idea, datos, clients, memory, session_number, store, **kw):
            o = StrategyOutcome(idea=idea, strategy_id="MEAN_xauusd_1h_abc",
                                n_trades_is=70, n_trades_oos=9999)
            o.dropped_at, o.reason = DROPPED_AT_GATES, "sin meseta: solo el 4% de la malla supera el piso"
            o.sharpe_ajuste, o.ancho_meseta = 1.1, 0.04
            o.sharpe_ajuste_costes_x2, o.ratio_coste_expectancy = -0.31, 0.62
            return o

        monkeypatch.setattr(h, "procesar_idea", falso)
        # `store=None`: si las métricas se siguieran leyendo de la base, aquí
        # llegarían todas en None.
        c = _ctx(presupuesto=2)
        r = h.enviar_al_laboratorio(c, IDEA)

        assert r.sharpe_ajuste == 1.1 and r.ancho_meseta == 0.04
        assert r.sharpe_ajuste_costes_x2 == -0.31
        assert "9999" not in r.model_dump_json()

    def test_ya_no_existe_la_lectura_de_la_base(self):
        assert not hasattr(h, "metricas_de_ajuste")


class TestVetoDelRiskManagerConsultado:
    def test_su_motivo_libre_sale_oculto(self):
        """I1: `auto_veto_triggered=False` en un veto quiere decir que lo
        escribió el Risk Manager consultado, en texto libre."""
        ctx = _ctx()
        ctx.memory.vetoed_strategies = [VetoRecord(
            id="v2", strategy_name="Libre", strategy_type="momentum",
            scope={"symbol": "ndx", "timeframe": "4h"},
            veto_reason="ninguna variante resultó rentable: Sharpe OOS 0.5231",
            veto_date=date.today(), auto_veto_triggered=False, session_number=1)]
        m = h.consultar_memoria(ctx)
        assert m.vetos[0].motivo == "descartada en la evaluación"


class TestParamHints:
    @pytest.mark.parametrize("hints, trozo", [
        ({"_nota": "no tocar"}, "'_nota'"),
        ({"max_barras_FIJO": 122}, "'max_barras_FIJO': el valor es int"),
        ({"nota_saturacion": "texto"}, "'nota_saturacion': el valor es str"),
        ({"lookback": [96]}, "'lookback': 1 valores"),
        ({"lookback": [1, 2, 3, 4, 5, 6, 7]}, "'lookback': 7 valores"),
        ({"lookback": [10, "veinte"]}, "'lookback': la lista tiene valores que no son números"),
        ({"lookback": [True, False]}, "no son números"),
        ({"lookback": [1, float("nan")]}, "no son números"),
        ({"lookback": [1, float("inf")]}, "no son números"),
        ({f"p{i}": [1, 2] for i in range(6)}, "6 claves"),
    ])
    def test_detecta_la_basura_del_humo(self, hints, trozo):
        problemas = h.problemas_de_param_hints(hints)
        assert any(trozo in p for p in problemas), problemas

    def test_una_grilla_buena_no_tiene_problemas(self):
        assert h.problemas_de_param_hints(
            {"rsi_period": [10, 14, 20], "umbral": [0.5, 1.0, 1.5]}) == []

    def test_sin_parametros_libres_vale(self):
        assert h.problemas_de_param_hints({}) == []

    def test_param_hints_invalidos_no_gastan_ni_marcan_la_firma(self, monkeypatch):
        from team_agent.agents.researcher import signature
        monkeypatch.setattr(h, "procesar_idea",
                            lambda *a, **k: (_ for _ in ()).throw(AssertionError("no")))
        c = _ctx()
        idea = {**IDEA, "param_hints": {"lookback": 96, "_nota": "x"}}
        r = h.enviar_al_laboratorio(c, idea)
        assert r.decision == "idea_invalida"
        assert r.motivo.startswith("param_hints: ")
        assert "'lookback'" in r.motivo and "'_nota'" in r.motivo
        assert c.envios_usados == 0 and c.n_idea_invalida == 1
        assert signature(StrategyIdea(**idea)) not in c.evaluadas

    def test_un_esquema_incompleto_tambien_cuenta_como_idea_invalida(self):
        c = _ctx()
        h.enviar_al_laboratorio(c, {"name": "sin campos"})
        assert c.n_idea_invalida == 1


class TestCeldaSaturada:
    """IDEA (mean_reversion, xauusd, 1h) cae en reversion 1h xauusd."""

    def _ctx_con_mapa(self, presupuesto=5):
        from mesa.reparto import clasificar, cuotas
        from team_agent.agents.terreno import Celda, MapaTerreno
        c = _ctx(presupuesto=presupuesto)
        c.terreno = MapaTerreno("claude-mesa", 1, (Celda("reversion", "1h", "xauusd", 5, 0, 1, 2, 2),))
        c.reparto, c.cuotas = clasificar(c.terreno), cuotas(presupuesto)
        return c

    def _falso(self, monkeypatch):
        """Laboratorio falso: por defecto la idea cae como vetada; con
        entry_condition "APROB..." se aprueba y con "BOOM..." revienta (ERROR_n)."""
        def procesar(idea, *a, **kw):
            if idea.entry_condition.startswith("BOOM"):
                raise RuntimeError("revienta")
            return StrategyOutcome(idea=idea, strategy_id=f"S{kw['n']}",
                                   approved=idea.entry_condition.startswith("APROB"),
                                   dropped_at=None if idea.entry_condition.startswith("APROB")
                                   else DROPPED_AT_GATES)
        monkeypatch.setattr(h, "procesar_idea", procesar)

    # Una caída en reversion 4h xauusd: misma familia e instrumento que IDEA,
    # otro timeframe (celda nueva en el mapa de prueba).
    CAIDA_4H = {**IDEA, "timeframe": "4h", "entry_condition": "c4h"}

    def test_sin_iteracion_de_no_gasta(self, monkeypatch):
        self._falso(monkeypatch)
        c = self._ctx_con_mapa()
        r = h.enviar_al_laboratorio(c, IDEA)
        assert r.decision == "celda_saturada" and c.envios_usados == 0
        assert c.n_celda_saturada == 1 and c.saturadas_usadas == 0

    def test_con_iteracion_de_un_envio_de_la_sesion_pasa_y_el_cupo_se_agota(self, monkeypatch):
        self._falso(monkeypatch)
        c = self._ctx_con_mapa(presupuesto=5)            # cuotas(5).saturadas_max == 1
        # La caída es de otro timeframe (4h): se acepta, el Forense puede
        # recomendar subir de timeframe por costes.
        assert h.enviar_al_laboratorio(c, self.CAIDA_4H).strategy_id == "S1"
        assert h.enviar_al_laboratorio(c, {**IDEA, "instruments": ["eurusd"],
                                           "entry_condition": "c2"}).strategy_id == "S2"
        r = h.enviar_al_laboratorio(c, {**IDEA, "entry_condition": "e2"}, iteracion_de="S1")
        assert r.decision != "celda_saturada" and c.saturadas_usadas == 1
        assert c.celdas_enviadas[3] == (("reversion", "1h", "xauusd"), "saturada")
        r = h.enviar_al_laboratorio(c, {**IDEA, "entry_condition": "e3"}, iteracion_de="S1")
        assert r.decision == "celda_saturada" and "ya se usaron" in r.motivo
        assert c.envios_usados == 3

    def _rechaza(self, c, iteracion_de, **cambios):
        usados = c.envios_usados
        r = h.enviar_al_laboratorio(c, {**IDEA, "entry_condition": "it", **cambios},
                                    iteracion_de=iteracion_de)
        assert r.decision == "celda_saturada", r
        assert "misma familia e instrumento" in r.motivo
        assert c.envios_usados == usados and c.saturadas_usadas == 0
        return r

    def test_iterar_una_aprobada_no_abre_la_celda(self, monkeypatch):
        self._falso(monkeypatch)
        c = self._ctx_con_mapa()
        h.enviar_al_laboratorio(c, {**self.CAIDA_4H, "entry_condition": "APROB"})
        self._rechaza(c, "S1")

    def test_iterar_un_error_no_abre_la_celda(self, monkeypatch):
        self._falso(monkeypatch)
        c = self._ctx_con_mapa()
        h.enviar_al_laboratorio(c, {**self.CAIDA_4H, "entry_condition": "BOOM"})
        assert [o.strategy_id for o in c.outcomes] == ["ERROR_1"]
        self._rechaza(c, "ERROR_1")

    def test_iterar_una_iteracion_no_abre_la_celda(self, monkeypatch):
        self._falso(monkeypatch)
        c = self._ctx_con_mapa()
        h.enviar_al_laboratorio(c, self.CAIDA_4H)                                # S1
        h.enviar_al_laboratorio(c, {**self.CAIDA_4H, "entry_condition": "c4h-bis"},
                                iteracion_de="S1")                               # S2, iteración
        self._rechaza(c, "S2")

    @pytest.mark.parametrize("otra", [{"type": "momentum"}, {"instruments": ["eurusd"]}])
    def test_iterar_una_caida_de_otra_familia_o_instrumento_no_abre_la_celda(self, monkeypatch, otra):
        self._falso(monkeypatch)
        c = self._ctx_con_mapa()
        h.enviar_al_laboratorio(c, {**self.CAIDA_4H, **otra})
        self._rechaza(c, "S1")

    def test_cupo_de_saturadas_y_una_por_celda(self, monkeypatch):
        from mesa.reparto import clasificar, cuotas
        from team_agent.agents.terreno import Celda, MapaTerreno
        self._falso(monkeypatch)
        c = _ctx(presupuesto=23)                                  # saturadas_max == 2
        c.terreno = MapaTerreno("claude-mesa", 1, tuple(
            Celda("reversion", "1h", s, 5, 0, 1, 2, 2) for s in ("xauusd", "ndx", "sp500")))
        c.reparto, c.cuotas = clasificar(c.terreno), cuotas(23)
        assert c.cuotas.saturadas_max == 2
        for i, s in enumerate(("xauusd", "ndx", "sp500"), start=1):   # caídas S1..S3 en 4h
            h.enviar_al_laboratorio(c, {**self.CAIDA_4H, "instruments": [s], "entry_condition": f"c{s}"})
        assert h.enviar_al_laboratorio(c, {**IDEA, "entry_condition": "x1"},
                                       iteracion_de="S1").decision != "celda_saturada"
        r = h.enviar_al_laboratorio(c, {**IDEA, "entry_condition": "x2"}, iteracion_de="S1")
        assert r.decision == "celda_saturada" and "esta celda" in r.motivo
        assert h.enviar_al_laboratorio(c, {**IDEA, "instruments": ["ndx"], "entry_condition": "n1"},
                                       iteracion_de="S2").decision != "celda_saturada"
        r = h.enviar_al_laboratorio(c, {**IDEA, "instruments": ["sp500"], "entry_condition": "p1"},
                                    iteracion_de="S3")
        assert r.decision == "celda_saturada" and "ya se usaron" in r.motivo
        assert c.saturadas_usadas == 2 and c.envios_usados == 5

    def test_iteracion_de_inventado_no_abre_la_celda(self, monkeypatch):
        self._falso(monkeypatch)
        c = self._ctx_con_mapa()
        r = h.enviar_al_laboratorio(c, IDEA, iteracion_de="NO_EXISTE")
        assert r.decision == "celda_saturada" and c.envios_usados == 0

    def test_una_duplicada_devuelve_el_cupo(self, monkeypatch):
        from team_agent.agents.researcher import signature
        self._falso(monkeypatch)
        c = self._ctx_con_mapa()
        h.enviar_al_laboratorio(c, self.CAIDA_4H)
        c.evaluadas.add(signature(StrategyIdea(**IDEA)))
        r = h.enviar_al_laboratorio(c, IDEA, iteracion_de="S1")
        assert r.decision == "duplicada" and c.saturadas_usadas == 0
        # El cupo de la celda también vuelve: la siguiente iteración entra.
        r = h.enviar_al_laboratorio(c, {**IDEA, "entry_condition": "e9"}, iteracion_de="S1")
        assert r.decision != "celda_saturada" and c.saturadas_usadas == 1

    # I3: fuera de las saturadas, iteracion_de también se valida (de esta
    # sesión, una caída, no una iteración); si no, no gasta ni se anota.
    def _invalida(self, c, iteracion_de, trozo):
        usados = c.envios_usados
        r = h.enviar_al_laboratorio(c, {**IDEA, "instruments": ["eurusd"], "entry_condition": "it"},
                                    iteracion_de=iteracion_de)
        assert r.decision == "idea_invalida", r
        assert "iteracion_de" in r.motivo and trozo in r.motivo
        assert c.envios_usados == usados and iteracion_de not in c.iteraciones.values()
        return r

    def test_fuera_de_saturadas_un_id_inventado_no_gasta(self, monkeypatch):
        self._falso(monkeypatch)
        c = self._ctx_con_mapa()
        self._invalida(c, "S9_TYPO", "no es un envío de esta sesión")
        assert c.n_idea_invalida == 1 and c.n_celda_saturada == 0

    def test_fuera_de_saturadas_iterar_una_aprobada_no_gasta(self, monkeypatch):
        self._falso(monkeypatch)
        c = self._ctx_con_mapa()
        h.enviar_al_laboratorio(c, {**self.CAIDA_4H, "entry_condition": "APROB"})
        self._invalida(c, "S1", "aprobada")

    def test_fuera_de_saturadas_iterar_una_iteracion_no_gasta(self, monkeypatch):
        self._falso(monkeypatch)
        c = self._ctx_con_mapa()
        h.enviar_al_laboratorio(c, self.CAIDA_4H)                                # S1
        h.enviar_al_laboratorio(c, {**self.CAIDA_4H, "entry_condition": "c4h-bis"},
                                iteracion_de="S1")                               # S2
        assert c.iteraciones == {2: "S1"}
        self._invalida(c, "S2", "iteración")
        assert c.iteraciones == {2: "S1"}

    def test_fuera_de_saturadas_una_caida_valida_se_acepta_y_se_anota(self, monkeypatch):
        self._falso(monkeypatch)
        c = self._ctx_con_mapa()
        h.enviar_al_laboratorio(c, self.CAIDA_4H)                                # S1, reversion xauusd
        # Otra familia y otro instrumento, en una celda no saturada: vale.
        r = h.enviar_al_laboratorio(c, {**IDEA, "type": "momentum", "instruments": ["eurusd"],
                                        "entry_condition": "it"}, iteracion_de="S1")
        assert r.decision != "idea_invalida" and r.strategy_id == "S2"
        assert c.iteraciones == {2: "S1"} and c.envios_usados == 2

    def test_sin_mapa_no_hay_regla_y_se_anota_la_celda(self, monkeypatch):
        self._falso(monkeypatch)
        c = _ctx()
        assert h.enviar_al_laboratorio(c, IDEA).strategy_id == "S1"
        assert c.celdas_enviadas == {1: (("reversion", "1h", "xauusd"), "sin_mapa")}

    @pytest.mark.parametrize("modo", ["completa", "sin_memoria", "solo_vetos"])
    def test_sin_mapa_nunca_hay_celda_saturada(self, monkeypatch, modo):
        """En los brazos sin terreno el reparto es inerte: ni rechazos ni cupo
        ni texto de reparto, por muchos envíos que caigan en la misma celda."""
        self._falso(monkeypatch)
        c = _ctx(presupuesto=6, modo=modo)
        for i in range(6):
            r = h.enviar_al_laboratorio(c, {**IDEA, "entry_condition": f"e{i}"})
            assert r.decision != "celda_saturada"
        assert c.envios_usados == 6 and c.n_celda_saturada == 0 and c.saturadas_usadas == 0
        assert h.consultar_memoria(c).reparto_de_la_sesion == ""

    def test_consultar_memoria_dice_como_va_el_reparto(self, monkeypatch):
        self._falso(monkeypatch)
        c = self._ctx_con_mapa()
        h.enviar_al_laboratorio(c, {**IDEA, "instruments": ["eurusd"]})
        m = h.consultar_memoria(c)
        assert "nuevas 1 (mínimo 1)" in m.reparto_de_la_sesion
        assert h.consultar_memoria(_ctx()).reparto_de_la_sesion == ""
