"""Cuánto cuesta y cuánto tarda cada rol, por separado.

POR QUÉ HACE FALTA
    El consumo se medía por **cliente**, y en un equipo homogéneo los ocho roles
    comparten el mismo objeto: el total salía bien y el reparto no existía. No
    se podía responder cuánto se lleva el Challenger frente al Evaluator, ni
    cuánto del gasto es el Coder.

    Son tres preguntas de la tesis, no contabilidad interna:

    1. **El presupuesto.** El Coder es el 72-88% del tiempo; si además fuera el
       80% del coste, es el único sitio donde optimizar cambia algo.
    2. **El ablation "sin Challenger".** Comparar una arquitectura con y sin un
       rol exige saber qué costaba ese rol. Sin el dato, la comparación solo
       puede hablar de calidad y no de si compensa.
    3. **La comparación entre equipos.** Dos equipos con la misma tasa de
       aprobación y coste distinto no son equivalentes, y el coste por
       estrategia aprobada es la medida que lo dice.

CÓMO
    `Contable` envuelve un cliente y anota bajo qué rol se hizo cada llamada.
    El cliente envuelto sigue cumpliendo el mismo protocolo, así que los agentes
    no se enteran y no hay que tocarlos.

    El reparto se guarda por sesión y rol en `session_costs`, no agregado: una
    vez sumado no se puede volver a separar.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from team_agent.llm import client as _cliente
from team_agent.llm.client import ultima_llamada, ultimo_detalle


@dataclass
class GastoDeRol:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    # Las llamadas que fallaron cuentan igual: se pagan y se esperan, y un
    # equipo que reintenta mucho es más caro aunque acabe en el mismo sitio.
    failures: int = 0
    # Por tipo de token y en dólares (decisions/0185). Quedan en cero con clientes que no
    # los informan; `input_tokens` sigue siendo la suma de los tres tipos.
    fresh_input_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0

    _DETALLE = ("fresh_input_tokens", "cache_creation_tokens", "cache_read_tokens", "cost_usd")


class Libro:
    """Reparto del gasto por rol dentro de una sesión."""

    def __init__(self) -> None:
        self._por_rol: dict[str, GastoDeRol] = {}
        # Varios roles corren a la vez cuando las ideas van en paralelo, y
        # `x += 1` no es atómico.
        self._lock = threading.Lock()

    def anotar(self, rol: str, entrada: int, salida: int, segundos: float,
               fallo: bool = False, detalle: dict | None = None) -> None:
        with self._lock:
            g = self._por_rol.setdefault(rol, GastoDeRol())
            g.calls += 1
            g.input_tokens += entrada
            g.output_tokens += salida
            g.seconds += segundos
            g.failures += int(fallo)
            for k in GastoDeRol._DETALLE:
                setattr(g, k, getattr(g, k) + (detalle or {}).get(k, 0))

    def por_rol(self) -> dict[str, GastoDeRol]:
        with self._lock:
            return dict(self._por_rol)

    def total(self) -> GastoDeRol:
        t = GastoDeRol()
        for g in self.por_rol().values():
            t.calls += g.calls
            t.input_tokens += g.input_tokens
            t.output_tokens += g.output_tokens
            t.seconds += g.seconds
            t.failures += g.failures
            for k in GastoDeRol._DETALLE:
                setattr(t, k, getattr(t, k) + getattr(g, k))
        return t


def _reiniciar_marcador() -> None:
    """Deja el marcador a cero para no heredar el de la llamada anterior.

    Si una llamada no devuelve consumo —un error de red antes de responder— sin
    esto se le atribuiria el gasto de la anterior de ese mismo hilo.
    """
    _cliente._ultima.valor = None
    _cliente._ultima.detalle = None


@dataclass
class Contable:
    """Un cliente LLM que además anota bajo qué rol se le llamó.

    Cumple el mismo protocolo que el cliente que envuelve, así que los agentes
    lo reciben sin cambiar nada.
    """

    inner: object
    rol: str
    libro: Libro = field(default_factory=Libro)

    @property
    def model(self) -> str:
        return getattr(self.inner, "model", "?")

    @property
    def usage(self):
        return self.inner.usage

    def complete(self, prompt: str) -> str:
        # El consumo lo declara el propio cliente para ESTA llamada. Medir su
        # acumulado antes y despues seria incorrecto: los ocho roles comparten
        # el objeto y las ideas van en paralelo, asi que el delta recogeria
        # tambien lo que gastaron los otros hilos (decisions/0041).
        _reiniciar_marcador()
        t0 = time.monotonic()
        fallo = False
        try:
            return self.inner.complete(prompt)
        except Exception:
            # Una respuesta truncada o un error de red se pagan igual: el
            # coste real incluye lo que no sirvió.
            fallo = True
            raise
        finally:
            entrada, salida = ultima_llamada() or (0, 0)
            self.libro.anotar(self.rol, entrada, salida, time.monotonic() - t0, fallo,
                              detalle=ultimo_detalle())


def repartir(clientes_por_rol: dict[str, object], libro: Libro | None = None):
    """Envuelve cada cliente con su rol y devuelve (envueltos, libro)."""
    libro = libro or Libro()
    return {rol: Contable(c, rol, libro) for rol, c in clientes_por_rol.items()}, libro
