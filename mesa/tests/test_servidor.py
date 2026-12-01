"""El servidor MCP expone exactamente cinco herramientas y devuelve JSON."""
import asyncio
import json

import pytest

from mesa import herramientas
from mesa.agentes import PALABRAS_PROHIBIDAS
from mesa.contexto import ContextoMesa
from mesa.saneado import ResultadoLaboratorio
from mesa.servidor import NOMBRES, ServidorEnHilo, construir_servidor, texto_de
from team_agent.llm.client import SinSaldo
from team_agent.schemas.memory import TeamMemory


def _ctx():
    return ContextoMesa(datos=None, clients=None, memory=TeamMemory(team_name="claude-mesa"), store=None,
                        team="claude-mesa", session_number=1, presupuesto=2,
                        modo_memoria="completa", modo_debate="una_pasada", modo_stop="sin_stop",
                        market_regime=None, evaluadas=set())


def test_lista_exactamente_las_cinco_herramientas():
    s = construir_servidor(_ctx())
    nombres = sorted(t.name for t in asyncio.run(s.list_tools()))
    assert nombres == sorted(NOMBRES)
    assert len(NOMBRES) == 5 and "fichas_instrumento" in NOMBRES


def test_las_descripciones_no_mencionan_el_tramo_de_evaluacion():
    s = construir_servidor(_ctx())
    for t in asyncio.run(s.list_tools()):
        d = (t.description or "").lower()
        for palabra in PALABRAS_PROHIBIDAS + ("evaluación",):
            assert palabra not in d, (t.name, palabra)


def test_consultar_memoria_devuelve_json_y_deja_registro():
    c = _ctx()
    s = construir_servidor(c)
    r = asyncio.run(s.call_tool("consultar_memoria", {}))
    d = json.loads(texto_de(r))
    assert "resumen" in d and d["envios_restantes"] == 2
    assert c.registro[-1]["herramienta"] == "consultar_memoria"


def test_consultar_vecindario_describe_el_formato_del_par():
    # H12: el par se pasa como "a-b" (p. ej. "xauusd-xagusd"); la descripción de la
    # herramienta es lo único que un LLM lee antes de llamarla.
    s = construir_servidor(_ctx())
    tools = {t.name: t for t in asyncio.run(s.list_tools())}
    d = tools["consultar_vecindario"].description or ""
    assert "xauusd-xagusd" in d
    assert "las dos patas unidas por guion" in d
    assert "evaluación" not in d.lower()


def test_consultar_vecindario_devuelve_json_y_deja_registro():
    c = _ctx()
    s = construir_servidor(c)
    r = asyncio.run(s.call_tool("consultar_vecindario",
                                {"symbol": "xauusd", "timeframe": "4h", "tipo": "breakout"}))
    d = json.loads(texto_de(r))
    assert set(d) == {"celda", "familia_en_timeframe", "reglas", "vetos", "disponible"}
    assert c.registro[-1]["herramienta"] == "consultar_vecindario"
    assert c.registro[-1]["args"] == {"symbol": "xauusd", "timeframe": "4h", "tipo": "breakout"}


def test_enviar_al_laboratorio_pasa_los_campos_de_la_idea(monkeypatch):
    recibidas = []

    def falso(ctx, idea, iteracion_de=None):
        recibidas.append(idea)
        return ResultadoLaboratorio(strategy_id="s", decision="aprobada", motivo="ok", envios_restantes=1)
    monkeypatch.setattr(herramientas, "enviar_al_laboratorio", falso)
    s = construir_servidor(_ctx())
    idea = {"name": "n", "source": "self-generated", "type": "momentum", "rationale": "r",
            "entry_condition": "e", "exit_condition": "x", "instruments": ["ndx"], "timeframe": "4h",
            "risk_profile": "moderate", "regime_fit": ["bull"], "param_hints": {"p": [1, 2]}}
    r = asyncio.run(s.call_tool("enviar_al_laboratorio", idea))
    assert json.loads(texto_de(r))["decision"] == "aprobada"
    assert recibidas[0]["instruments"] == ["ndx"] and recibidas[0]["param_hints"] == {"p": [1, 2]}


IDEA_COMPLETA = {"name": "n", "source": "self-generated", "type": "momentum", "rationale": "r",
                 "entry_condition": "e", "exit_condition": "x", "instruments": ["ndx"],
                 "timeframe": "4h", "risk_profile": "moderate", "regime_fit": ["bull"],
                 "param_hints": {"p": [1, 2]}}


def test_una_llamada_sin_exit_condition_se_registra_como_idea_invalida():
    """Sesión 2 del humo: cuatro envíos sin exit_condition/instruments murieron
    en la validación del SDK y no quedaron en el registro."""
    c = _ctx()
    s = construir_servidor(c)
    incompleta = {k: v for k, v in IDEA_COMPLETA.items() if k not in ("exit_condition", "instruments")}
    r = asyncio.run(s.call_tool("enviar_al_laboratorio", incompleta))
    d = json.loads(texto_de(r))
    assert d["decision"] == "idea_invalida"
    assert "exit_condition" in d["motivo"] and "instruments" in d["motivo"]
    assert c.envios_usados == 0 and c.n_idea_invalida == 1
    assert c.registro[-1]["herramienta"] == "enviar_al_laboratorio"
    assert '"idea_invalida"' in c.registro[-1]["respuesta"]


def test_iteracion_de_llega_a_la_herramienta_y_al_registro(monkeypatch):
    recibidas = []

    def falso(ctx, idea, iteracion_de=None):
        recibidas.append(iteracion_de)
        return ResultadoLaboratorio(strategy_id="s2", decision="vetada", motivo="m", envios_restantes=0)
    monkeypatch.setattr(herramientas, "enviar_al_laboratorio", falso)
    c = _ctx()
    s = construir_servidor(c)
    asyncio.run(s.call_tool("enviar_al_laboratorio", {**IDEA_COMPLETA, "iteracion_de": "MOME_ndx_4h_a"}))
    assert recibidas == ["MOME_ndx_4h_a"]
    assert c.registro[-1]["args"]["iteracion_de"] == "MOME_ndx_4h_a"


def test_fichas_en_lote_devuelve_json_y_deja_registro():
    c = _ctx()                                  # datos=None: cada ficha falla y se informa
    s = construir_servidor(c)
    r = asyncio.run(s.call_tool("fichas_instrumento",
                                {"pares": [{"symbol": "xauusd", "timeframe": "1h"}]}))
    d = json.loads(texto_de(r))
    assert d["fichas"] == [] and len(d["errores"]) == 1
    assert c.registro[-1]["herramienta"] == "fichas_instrumento"


def test_consultar_vecindario_y_memoria_con_terreno_en_modo_v2():
    """H5: con un mapa de terreno en el contexto y modo_memoria v2,
    consultar_vecindario devuelve disponible=true con la celda esperada y
    consultar_memoria trae un bloque "terreno" no vacío."""
    from team_agent.agents.terreno import Celda, MapaTerreno, describir_terreno

    c = _ctx()
    c.modo_memoria = "v2"
    c.terreno = MapaTerreno("claude-mesa", 1, (
        Celda("reversion", "1h", "xauusd", 12, 2, 1, 5, 4),))
    c.terreno_texto = describir_terreno(c.terreno)
    s = construir_servidor(c)

    r = asyncio.run(s.call_tool("consultar_vecindario",
                                {"symbol": "xauusd", "timeframe": "1h", "tipo": "mean_reversion"}))
    d = json.loads(texto_de(r))
    assert d["disponible"] is True
    assert (d["celda"]["envios"], d["celda"]["aprobadas"]) == (12, 2)

    r2 = asyncio.run(s.call_tool("consultar_memoria", {}))
    d2 = json.loads(texto_de(r2))
    assert d2["terreno"] != ""


def test_ficha_con_error_se_registra_y_el_modelo_recibe_el_motivo_real():
    class _DatosSinBtc:
        def get(self, symbol, timeframe):
            raise KeyError("btcusd no está en el universo")

    c = _ctx()
    c.datos = _DatosSinBtc()
    s = construir_servidor(c)
    r = asyncio.run(s.call_tool("ficha_instrumento", {"symbol": "btcusd", "timeframe": "1h"}))
    d = json.loads(texto_de(r))
    assert "error" in d and "btcusd" in d["error"]
    assert c.registro[-1]["respuesta"].startswith("ERROR KeyError")


def test_sinsaldo_se_repropaga_en_vez_de_registrarse_como_error(monkeypatch):
    def sin_saldo(ctx):
        raise SinSaldo("sin crédito")
    monkeypatch.setattr(herramientas, "consultar_memoria", sin_saldo)
    s = construir_servidor(_ctx())
    with pytest.raises(Exception) as exc_info:
        asyncio.run(s.call_tool("consultar_memoria", {}))
    culpable = exc_info.value if isinstance(exc_info.value, SinSaldo) else exc_info.value.__cause__
    assert isinstance(culpable, SinSaldo)


def test_servidor_en_hilo_abre_un_puerto_y_lo_cierra():
    import socket
    s = construir_servidor(_ctx())
    with ServidorEnHilo(s) as srv:
        assert srv.url.startswith("http://127.0.0.1:") and srv.url.endswith("/mcp")
        puerto = int(srv.url.rsplit(":", 1)[1].split("/")[0])
        with socket.socket() as sk:
            assert sk.connect_ex(("127.0.0.1", puerto)) == 0


def test_enviar_avisa_de_la_celda_saturada():
    s = construir_servidor(_ctx())
    d = {t.name: t for t in asyncio.run(s.list_tools())}["enviar_al_laboratorio"].description
    assert "celda_saturada sin gastar" in d and "misma familia e instrumento" in d


def test_enviar_avisa_de_que_iteracion_de_se_valida():
    s = construir_servidor(_ctx())
    d = {t.name: t for t in asyncio.run(s.list_tools())}["enviar_al_laboratorio"].description
    assert "iteracion_de que no sea un envío caído de esta sesión" in d
    assert "idea_invalida sin gastar" in d
