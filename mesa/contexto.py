"""El estado de una sesión de la mesa, compartido por las herramientas.

El modelo nunca lo ve: vive en el proceso del runner, detrás del servidor MCP.
El presupuesto se reserva bajo candado porque el Líder puede lanzar varios
envíos en un mismo turno y el CLI los ejecuta en paralelo.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from mesa.config import ENVIOS_EN_PARALELO


@dataclass
class ContextoMesa:
    datos: object
    clients: object
    memory: object
    store: object
    team: str
    session_number: int
    presupuesto: int
    modo_memoria: str
    modo_debate: str
    modo_stop: str
    market_regime: str | None
    evaluadas: set[str]
    experiment_dir: object = None
    # El mapa de terreno de la sesión (decisions/0148), calculado una vez antes
    # de lanzar al Líder. `terreno` es el `MapaTerreno` que sirve
    # `consultar_vecindario` sin volver a la base; `terreno_texto`, lo que
    # devuelve `consultar_memoria`. Los dos quedan en `None` en los brazos que
    # no ven el terreno.
    terreno: object = None
    terreno_texto: str | None = None
    # Lo pone `mesa/sesion.py` en cuanto el Líder termina y antes de drenar:
    # una llamada tardía del CLI no puede arrancar un envío que ya nadie va a
    # esperar (gastaría presupuesto y su outcome llegaría fuera de la sesión).
    cerrando: bool = False
    n_duplicadas: int = 0
    n_fuera_universo: int = 0
    # Llamadas a `enviar_al_laboratorio` rechazadas por esquema o por
    # `param_hints` mal formados (no gastan). Verdad del servidor (decisions/0157).
    n_idea_invalida: int = 0
    # Número de envío -> strategy_id que itera. Lo escribe el servidor, no el
    # informe del Líder: la tasa de iteración es verdad del servidor (0154).
    iteraciones: dict[int, str] = field(default_factory=dict)
    # Caché de fichas: la ficha es una función pura de (symbol, timeframe) y del
    # tramo de ajuste, así que se calcula una vez por sesión (decisions/0158).
    fichas: dict = field(default_factory=dict)
    n_fichas: int = 0              # fichas pedidas (sueltas o en lote)
    n_fichas_en_cache: int = 0     # de ellas, servidas sin recalcular
    # El reparto del presupuesto (decisions/0155). `reparto` (Clasificacion) y
    # `cuotas` (Cuotas) los pone `mesa/sesion.py` cuando la sesión ve el
    # terreno; con None no hay regla de saturación ni texto de reparto.
    reparto: object = None
    cuotas: object = None
    # Número de envío -> (celda, categoría al enviar). La categoría se fija al
    # enviar: el mapa no cambia dentro de la sesión, y medirla después la
    # recalcularía contra otro mapa. Sin terreno la categoría es "sin_mapa".
    celdas_enviadas: dict = field(default_factory=dict)
    saturadas_usadas: int = 0       # cupo duro de saturadas ya tomado
    # Celdas saturadas que ya recibieron su único envío de la sesión.
    celdas_saturadas_tomadas: set = field(default_factory=set)
    n_celda_saturada: int = 0       # llamadas rechazadas por celda saturada (no gastan)
    registro: list[dict] = field(default_factory=list)
    _outcomes: dict[int, object] = field(default_factory=dict)
    _usados: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    semaforo: threading.BoundedSemaphore = field(
        default_factory=lambda: threading.BoundedSemaphore(ENVIOS_EN_PARALELO))

    def reservar_envio(self) -> int | None:
        """Devuelve el número de envío (1..presupuesto) o None si no queda."""
        with self.lock:
            if self._usados >= self.presupuesto:
                return None
            self._usados += 1
            return self._usados

    def registrar_outcome(self, n: int, outcome) -> None:
        with self.lock:
            self._outcomes[n] = outcome

    @property
    def outcomes(self) -> list:
        with self.lock:
            return [self._outcomes[k] for k in sorted(self._outcomes)]

    @property
    def outcomes_numerados(self) -> dict[int, object]:
        """Número de envío -> outcome (para cruzar con `iteraciones`)."""
        with self.lock:
            return dict(self._outcomes)

    @property
    def envios_usados(self) -> int:
        with self.lock:
            return self._usados

    @property
    def envios_restantes(self) -> int:
        return self.presupuesto - self.envios_usados

    def anotar(self, herramienta: str, args: dict, respuesta: str) -> None:
        with self.lock:
            self.registro.append({"ts": time.time(), "herramienta": herramienta,
                                  "args": args, "respuesta": respuesta[:2000]})
