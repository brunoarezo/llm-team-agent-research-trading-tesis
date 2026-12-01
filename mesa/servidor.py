"""El servidor MCP que el Líder ve. Corre en el proceso del runner.

Las herramientas son `async` y despachan a un hilo: la función real bloquea
(el laboratorio tarda minutos) y el Líder puede pedir varias a la vez.
Las descripciones son parte del prompt: no nombran nada del tramo de evaluación.
"""
from __future__ import annotations

import json
import socket
import threading
import time

import anyio
import uvicorn
from mcp.server.mcpserver import MCPServer

from mesa import herramientas
from team_agent.llm.client import SinSaldo

NOMBRES = ("consultar_memoria", "ficha_instrumento", "fichas_instrumento",
           "enviar_al_laboratorio", "consultar_vecindario")

DESC_MEMORIA = (
    "Lo que el equipo aprendió en sesiones anteriores: recuentos agregados, las últimas "
    "estrategias rechazadas con el motivo que se puede contar, y las reglas de diseño "
    "vigentes. Devuelve también cuántos envíos quedan.")
DESC_VECINDARIO = (
    "Lo que el equipo ya sabe de un ámbito concreto antes de gastar un envío: cuántas "
    "ideas de esa familia se enviaron en ese timeframe y ese instrumento, cuántas se "
    "aprobaron y en qué etapa cayeron las demás (solo recuentos enteros), las reglas de "
    "diseño que alcanzan a ese instrumento y timeframe y los últimos rechazos ahí. "
    "`symbol` es el instrumento, o en un par las dos patas unidas por guion, p. ej. "
    "`xauusd-xagusd`; `tipo` es el `type` de la hipótesis.")
DESC_FICHA = (
    "Estadísticas descriptivas del instrumento en el tramo de ajuste: barras por año, "
    "horas con mercado, fracción de barras a medianoche, volatilidad anualizada, "
    "movimiento medio por barra y el coste de ida y vuelta en puntos básicos, también "
    "expresado en movimientos de barra. Sirve para estimar cuántas operaciones caben y "
    "cuánto tiene que ganar cada una.")
DESC_FICHAS = (
    "Las fichas de varios instrumentos y timeframes en una sola llamada, con "
    "pares=[{\"symbol\": \"xauusd\", \"timeframe\": \"4h\"}, ...]. Mismo contenido que "
    "ficha_instrumento. La ficha no cambia dentro de una sesión: pedí cada una una sola vez.")
DESC_ENVIAR = (
    "Envía una idea completa al laboratorio, que la codifica, optimiza y juzga con los "
    "mismos controles del equipo de referencia. Gasta UN envío del presupuesto, caiga "
    "donde caiga. Devuelve la decisión, el motivo que se puede contar y lo medido sobre "
    "el tramo de ajuste: Sharpe, operaciones, ancho de meseta, parámetros elegidos, "
    "Sharpe al doble de costes y qué porcentaje del beneficio bruto por operación se "
    "llevan los costes. Si la idea es la iteración de un envío que cayó en esta sesión, "
    "pasá su strategy_id en iteracion_de; un iteracion_de que no sea un envío caído de esta "
    "sesión, o que ya fuera una iteración, vuelve como idea_invalida sin gastar. Si la celda está saturada vuelve celda_saturada "
    "sin gastar; solo entra la iteración de un envío caído de la misma familia e "
    "instrumento, con cupo.")


async def _despachar(ctx, nombre: str, args: dict, fn, *fnargs) -> str:
    """Corre `fn` en un hilo y deja registro del llamado, gane o pierda.

    "El servidor es la verdad": toda llamada queda en `ctx.registro`, incluso
    si `fn` revienta (símbolo fuera del universo, timeframe inválido, esquema
    de la idea incompleto). `SinSaldo` se repropaga tal cual — sin saldo la
    sesión no puede seguir, no es un error que el Investigador pueda corregir.
    Cualquier otra excepción se registra con su mensaje real y se devuelve al
    modelo como JSON (nunca se ve el transporte "Error executing tool ..."),
    para que el Investigador pueda ajustar el próximo intento.
    """
    try:
        r = await anyio.to_thread.run_sync(fn, ctx, *fnargs)
    except SinSaldo:
        raise
    except Exception as exc:  # noqa: BLE001 — el motivo real es lo que el modelo necesita
        texto = f"ERROR {type(exc).__name__}: {exc}"
        ctx.anotar(nombre, args, texto)
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)
    texto = r.model_dump_json()
    ctx.anotar(nombre, args, texto)
    return texto


def construir_servidor(ctx) -> MCPServer:
    server = MCPServer("laboratorio")

    @server.tool(name="consultar_memoria", description=DESC_MEMORIA)
    async def _memoria() -> str:
        return await _despachar(ctx, "consultar_memoria", {}, herramientas.consultar_memoria)

    @server.tool(name="consultar_vecindario", description=DESC_VECINDARIO)
    async def _vecindario(symbol: str, timeframe: str, tipo: str) -> str:
        return await _despachar(ctx, "consultar_vecindario",
                                 {"symbol": symbol, "timeframe": timeframe, "tipo": tipo},
                                 herramientas.consultar_vecindario, symbol, timeframe, tipo)

    @server.tool(name="ficha_instrumento", description=DESC_FICHA)
    async def _ficha(symbol: str, timeframe: str) -> str:
        return await _despachar(ctx, "ficha_instrumento", {"symbol": symbol, "timeframe": timeframe},
                                 herramientas.ficha, symbol, timeframe)

    @server.tool(name="fichas_instrumento", description=DESC_FICHAS)
    async def _fichas(pares: list[dict]) -> str:
        return await _despachar(ctx, "fichas_instrumento", {"pares": pares},
                                herramientas.fichas, pares)

    @server.tool(name="enviar_al_laboratorio", description=DESC_ENVIAR)
    async def _enviar(name: str | None = None, source: str | None = None, type: str | None = None,
                      rationale: str | None = None, entry_condition: str | None = None,
                      exit_condition: str | None = None, instruments: list[str] | None = None,
                      timeframe: str | None = None, risk_profile: str | None = None,
                      regime_fit: list[str] | None = None, param_hints: dict | None = None,
                      iteracion_de: str | None = None) -> str:
        # Todo opcional A PROPÓSITO (decisions/0157): una llamada incompleta tiene
        # que llegar a `_despachar`, quedar en el registro y volver como
        # `idea_invalida`, en vez de morir en la validación del SDK sin rastro.
        crudo = {"name": name, "source": source, "type": type, "rationale": rationale,
                 "entry_condition": entry_condition, "exit_condition": exit_condition,
                 "instruments": instruments, "timeframe": timeframe, "risk_profile": risk_profile,
                 "regime_fit": regime_fit, "param_hints": param_hints}
        idea = {k: v for k, v in crudo.items() if v is not None}
        return await _despachar(ctx, "enviar_al_laboratorio", {**idea, "iteracion_de": iteracion_de},
                                herramientas.enviar_al_laboratorio, idea, iteracion_de)

    return server


def texto_de(resultado) -> str:
    """Extrae el texto de lo que devuelve `MCPServer.call_tool`, sea una lista
    de bloques, una tupla (bloques, estructurado) o un objeto con `.content`."""
    if isinstance(resultado, tuple):
        resultado = resultado[0]
    bloques = getattr(resultado, "content", resultado)
    for b in bloques:
        t = getattr(b, "text", None)
        if t is not None:
            return t
    raise ValueError(f"sin texto en la respuesta: {resultado!r}")


def _puerto_libre() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServidorEnHilo:
    """Sirve el MCP por streamable-http en un hilo, en un puerto libre."""

    def __init__(self, server: MCPServer):
        self.server = server
        self.port = _puerto_libre()
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self._uv: uvicorn.Server | None = None
        self._hilo: threading.Thread | None = None

    def __enter__(self):
        cfg = uvicorn.Config(self.server.streamable_http_app(), host="127.0.0.1",
                             port=self.port, log_level="warning")
        self._uv = uvicorn.Server(cfg)
        self._hilo = threading.Thread(target=self._uv.run, daemon=True, name="mcp")
        self._hilo.start()
        t0 = time.time()
        while time.time() - t0 < 15:
            with socket.socket() as sk:
                if sk.connect_ex(("127.0.0.1", self.port)) == 0:
                    return self
            time.sleep(0.1)
        raise RuntimeError("el servidor MCP no abrió el puerto")

    def __exit__(self, *exc):
        if self._uv:
            self._uv.should_exit = True
        if self._hilo:
            self._hilo.join(10)
        return False
