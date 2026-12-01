"""Clientes LLM: la única pieza que cambia entre los cuatro equipos.

Fuente: decisions/0004 (los cuatro equipos reciben trato idéntico salvo el
modelo) y config/teams.py (qué modelo ocupa cada rol).

POR QUÉ SDK DIRECTOS Y NO UNA CAPA DE ABSTRACCIÓN
    Kimi es compatible con la API de OpenAI, así que un solo SDK cubre dos de
    los tres proveedores y solo Anthropic necesita el suyo. Con dos clientes
    finos se ve exactamente qué se envía a cada modelo, que es justo lo que hay
    que poder auditar: si los equipos no reciben el mismo prompt con los mismos
    parámetros, la comparación no mide lo que dice medir.

LO QUE DEBE SER IDÉNTICO ENTRE EQUIPOS
    El prompt, la temperatura, el límite de tokens y el número de reintentos.
    Lo único que varía es el modelo. `LLMConfig` agrupa esos parámetros
    precisamente para que se fijen en un solo sitio.

CONSUMO
    Cada llamada registra los tokens gastados. Con cuatro equipos y cientos de
    sesiones el coste es una restricción real del experimento, y no medirlo
    desde el principio hace imposible presupuestarlo.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field

# Proveedores compatibles con la API de OpenAI: basta cambiar la URL base.
OPENAI_COMPATIBLE_BASE_URLS = {
    "openai": None,  # por defecto
    "kimi": "https://api.moonshot.ai/v1",
}

ENV_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "kimi": "MOONSHOT_API_KEY",
}


class SinSaldo(RuntimeError):
    """La cuenta del proveedor se quedó sin crédito.

    Llega como un 429, igual que "el motor está sobrecargado", pero son
    situaciones opuestas: la sobrecarga se pasa sola y el reintento tiene
    sentido; la falta de saldo no se arregla esperando y **ninguna llamada
    posterior va a funcionar**.

    Se distingue para no gastar cuatro reintentos por llamada, y sobre todo
    para no dejar el diagnóstico enterrado en una traza de red: lo que hace
    falta es recargar, y el mensaje tiene que decirlo (decisions/0051).
    """


class RespuestaTruncada(RuntimeError):
    """El modelo llegó al límite de tokens antes de terminar.

    Existe porque su síntoma es engañoso. Una respuesta cortada a mitad del
    bloque de código abre ```python y nunca lo cierra, así que el extractor no
    encuentra nada y devuelve cadena vacía. El Coder entonces informaba de
    "falta la función obligatoria 'indicators'" —el modelo no olvidó nada, se
    quedó sin sitio— y gastaba sus tres intentos repitiendo el mismo error.

    Ocurrió en 4 de 20 ideas al pasar el Coder a la gama de código, que genera
    casi el doble de tokens que la de razonamiento (decisions/0038).

    El texto parcial viaja en `parcial`: sigue siendo evidencia de qué escribía
    el modelo, y se guarda como cualquier otro intento fallido.
    """

    def __init__(self, parcial: str, tokens: int):
        self.parcial = parcial
        self.tokens = tokens
        super().__init__(
            f"la respuesta se cortó al agotar el límite de {tokens} tokens; "
            "resuelve lo mismo con menos código: menos comentarios, sin "
            "docstrings largos y sin funciones auxiliares que no uses"
        )


@dataclass(frozen=True)
class LLMConfig:
    """Parámetros que deben ser IGUALES para los cuatro equipos.

    La temperatura queda fijada en 1.0 y NO es negociable: los tres modelos de
    Kimi rechazan cualquier otro valor con `invalid temperature: only 1 is
    allowed for this model`. Como el trato debe ser idéntico entre equipos, la
    única opción compatible con los cuatro es 1.0 — Claude y GPT sí la admiten.

    Consecuencia asumida: es la temperatura de máxima variabilidad, así que la
    reproducibilidad entre corridas es la peor posible. Refuerza la necesidad
    de réplicas independientes (PREREG-001 §5).
    """

    temperature: float = 1.0
    # 16.000 se quedaban cortos con la gama de código, que genera casi el
    # doble que la de razonamiento (decisions/0038).
    max_tokens: int = 4096
    timeout_seconds: float = 120.0
    # Explícito y no heredado del SDK: el docstring promete el mismo número de
    # reintentos para los cuatro equipos, y dos SDK distintos con dos valores
    # por defecto distintos romperían esa promesa en silencio. Importa más al
    # correr en paralelo, donde el 429 por límite de tasa deja de ser raro: sin
    # reintento, el equipo con la cuota más estrecha perdería estrategias por su
    # contrato de API y no por su modelo.
    max_retries: int = 4


# Consumo de la ULTIMA llamada hecha por ESTE hilo.
#
# Existe porque medir el acumulado del cliente antes y despues de una llamada
# no funciona en cuanto hay concurrencia: con las ideas en paralelo
# (decisions/0035) varios hilos comparten el mismo objeto cliente, asi que el
# delta de uno incluye lo que gastaron los otros mientras tanto. El reparto por
# rol salia inflado —830k frente a los 363k reales— y las llamadas cuadraban,
# que es lo que hacia el error dificil de ver (decisions/0041).
#
# `threading.local` da a cada hilo su propio hueco, y una llamada entera ocurre
# dentro de un solo hilo.
_ultima = threading.local()


def ultima_llamada() -> tuple[int, int] | None:
    """(tokens de entrada, de salida) de la ultima llamada de este hilo."""
    return getattr(_ultima, "valor", None)


def ultimo_detalle() -> dict | None:
    """Tokens por tipo y costo en dólares de la última llamada de este hilo, si el cliente
    los informa (decisions/0185). Solo el CLI los da; los demás clientes dejan None."""
    return getattr(_ultima, "detalle", None)


@dataclass
class Usage:
    """Consumo acumulado, para poder presupuestar el experimento."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    # Un mismo cliente lo comparten varios hilos al procesar ideas en paralelo,
    # y `x += 1` no es atómico: sin candado se pierden llamadas de la cuenta, y
    # el consumo es una restricción real del experimento.
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, input_tokens: int, output_tokens: int, detalle: dict | None = None) -> None:
        # El marcador por hilo se pone aqui, y no en cada cliente, para que
        # cualquier implementacion lo cumpla sin acordarse.
        _ultima.valor = (input_tokens, output_tokens)
        _ultima.detalle = detalle
        with self._lock:
            self.calls += 1
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens


@dataclass
class BaseClient:
    model: str
    config: LLMConfig = field(default_factory=LLMConfig)
    usage: Usage = field(default_factory=Usage)


def _es_sin_saldo(exc: Exception) -> bool:
    """Distingue el 429 de cuota agotada del de motor sobrecargado."""
    texto = str(exc).lower()
    return any(m in texto for m in (
        "insufficient balance", "exceeded_current_quota", "insufficient_quota",
        "suspended due to", "billing",
    ))


class OpenAICompatibleClient(BaseClient):
    """Sirve para OpenAI y para Kimi, que expone la misma interfaz."""

    def __init__(self, model: str, provider: str, config: LLMConfig | None = None) -> None:
        super().__init__(model=model, config=config or LLMConfig())
        if provider not in OPENAI_COMPATIBLE_BASE_URLS:
            raise ValueError(
                f"Proveedor {provider!r} no es compatible con OpenAI. "
                f"Usar {sorted(OPENAI_COMPATIBLE_BASE_URLS)}."
            )
        from openai import OpenAI

        self.provider = provider
        self._client = OpenAI(
            api_key=require_key(provider),
            base_url=OPENAI_COMPATIBLE_BASE_URLS[provider],
            timeout=self.config.timeout_seconds,
            max_retries=self.config.max_retries,
        )

    def complete(self, prompt: str) -> str:
        try:
            return self._completar(prompt)
        except Exception as exc:  # noqa: BLE001 — se reetiqueta y se relanza
            if _es_sin_saldo(exc):
                raise SinSaldo(
                    f"la cuenta de {self.provider} no tiene saldo: hay que "
                    "recargarla para seguir. Ninguna llamada va a funcionar "
                    "hasta entonces."
                ) from exc
            raise

    def _completar(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        if response.usage:
            self.usage.add(response.usage.prompt_tokens, response.usage.completion_tokens)
        texto = response.choices[0].message.content or ""
        if response.choices[0].finish_reason == "length":
            raise RespuestaTruncada(texto, self.config.max_tokens)
        return texto


class AnthropicClient(BaseClient):
    def __init__(self, model: str, config: LLMConfig | None = None) -> None:
        super().__init__(model=model, config=config or LLMConfig())
        from anthropic import Anthropic

        self.provider = "anthropic"
        self._client = Anthropic(
            api_key=require_key("anthropic"),
            timeout=self.config.timeout_seconds,
            max_retries=self.config.max_retries,
        )

    def complete(self, prompt: str) -> str:
        response = self._client.messages.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        self.usage.add(response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason == "max_tokens":
            raise RespuestaTruncada(
                "".join(b.text for b in response.content if hasattr(b, "text")),
                self.config.max_tokens,
            )
        return "".join(block.text for block in response.content if block.type == "text")


def require_key(provider: str) -> str:
    """Devuelve la clave del proveedor o falla diciendo cuál falta."""
    variable = ENV_KEYS.get(provider)
    if variable is None:
        raise ValueError(f"Proveedor desconocido: {provider!r}. Usar {sorted(ENV_KEYS)}.")
    key = os.environ.get(variable)
    if not key:
        raise RuntimeError(
            f"Falta la clave de {provider}: definir {variable} en el entorno o en .env."
        )
    return key


def available_providers() -> list[str]:
    """Proveedores con clave configurada. Útil para saber qué equipos se pueden correr."""
    return sorted(p for p, v in ENV_KEYS.items() if os.environ.get(v))


def build_client(provider: str, model: str, config: LLMConfig | None = None):
    """Crea el cliente del proveedor indicado."""
    if provider == "claude-cli":
        # Claude sin clave de API, a traves del CLI. SOLO para pilotos: el CLI
        # no expone temperatura ni max_tokens, que decisions/0004 exige fijar
        # identicos entre equipos (decisions/0057).
        from team_agent.llm.claude_cli import ClaudeCliClient

        return ClaudeCliClient(model, config)
    if provider == "anthropic":
        return AnthropicClient(model, config)
    if provider in OPENAI_COMPATIBLE_BASE_URLS:
        return OpenAICompatibleClient(model, provider, config)
    raise ValueError(f"Proveedor desconocido: {provider!r}.")
