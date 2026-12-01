"""Claude como modelo, a través del CLI de Claude Code en modo headless.

PARA QUÉ EXISTE, Y PARA QUÉ NO
    **Para pilotos, no para el experimento.** Sirve para responder ya la
    pregunta de si Claude propone ideas con más ventaja que Kimi, sin esperar a
    tener clave de API. No sirve para producir un resultado citable de la
    tesis, por el motivo de la sección siguiente.

    `config/teams.py` ya distingue las dos cosas con `MODELO_PILOTO`: los
    pilotos existen para encontrar defectos y tantear, no para medir modelos.

LO QUE NO SE PUEDE FIJAR, Y POR QUÉ IMPORTA
    decisions/0004 congela como idénticos entre los cuatro equipos el prompt,
    la **temperatura**, el límite de tokens y los reintentos. El CLI no expone
    ni temperatura ni `max_tokens`.

    Así que un equipo movido por aquí difiere de Team Kimi en algo más que el
    modelo, y cualquier diferencia medida no es atribuible al modelo. Es una
    limitación de la interfaz, no del andamiaje: no se arregla con código.

CÓMO SE CONSIGUE QUE SEA UN MODELO Y NO UN AGENTE
    El CLI es, por defecto, un agente de programación con herramientas, memoria
    de proyecto y contexto del directorio. Nada de eso puede entrar, o dejaría
    de ser comparable con una llamada a la API:

    - `--allowed-tools ""` — sin herramientas. No lee archivos ni busca en web.
    - `--system-prompt` — reemplaza el system prompt de agente por uno neutro.
    - `--exclude-dynamic-system-prompt-sections` — quita las secciones que el
      CLI inyecta sobre el entorno.
    - `cwd` en un directorio vacío — sin `CLAUDE.md`, sin repo, sin
      `decisions/`. Esto último es lo que de verdad importa: `decisions/` y
      `ESTADO.md` describen qué estrategias se aprobaron y con qué métricas
      fuera de muestra, así que un proceso que los leyera arrancaría
      contaminado con justo lo que la partición existe para ocultar.

    Verificado: preguntado por un archivo del directorio actual responde "NO
    SE", y preguntado por las estrategias aprobadas del proyecto, también.

    Cada invocación es un proceso nuevo sin memoria: no arrastra nada de una
    llamada a la siguiente, igual que la API.

CONTABILIDAD
    El CLI cachea su system prompt, así que `input_tokens` sale ridículamente
    bajo (2) y el grueso aparece en `cache_creation_input_tokens` y
    `cache_read_input_tokens`. Se suman los tres: lo que interesa medir es el
    coste real, no el que queda fuera de caché.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from team_agent.llm.client import BaseClient, LLMConfig

# System prompt neutro. Sustituye al del agente de programación, que hablaría
# de herramientas, de archivos y de trabajar en un repositorio.
SYSTEM_NEUTRO = (
    "Eres un modelo de lenguaje. Respondes exactamente lo que se te pide, "
    "sin usar herramientas, sin preguntar y sin añadir comentarios propios."
)


class ClaudeCliNoDisponible(RuntimeError):
    """No hay binario `claude` en el PATH."""


class ClaudeCliError(RuntimeError):
    """El CLI devolvió error o una respuesta que no se puede leer."""


# Reintentos ante un fallo transitorio del proceso. La sesión lanza cuatro
# ideas en paralelo, cada una invocando su propio `claude`, y alguno sale con
# código 1 sin escribir nada en stderr. Al repetir, funciona (decisions/0073).
REINTENTOS = 3
ESPERA_ENTRE_REINTENTOS = 5.0


def _caja() -> Path:
    """Directorio vacío desde el que se invoca, para que no vea ningún repo."""
    d = Path(tempfile.gettempdir()) / "team_agent_claude_cli"
    d.mkdir(exist_ok=True)
    return d


class ClaudeCliClient(BaseClient):
    """`complete(prompt) -> str` servido por el CLI, sin herramientas."""

    def __init__(self, model: str, config: LLMConfig | None = None,
                 binario: str | None = None) -> None:
        super().__init__(model=model, config=config or LLMConfig())
        self.provider = "claude-cli"
        self._exe = binario or shutil.which("claude")
        if not self._exe:
            raise ClaudeCliNoDisponible(
                "No hay binario `claude` en el PATH. Instalar con "
                "`npm install -g @anthropic-ai/claude-code`.")
        self._caja = _caja()

    def _comando(self) -> list[str]:
        return [
            self._exe, "-p",
            "--model", self.model,
            # Sin herramientas: tiene que comportarse como un modelo, no como
            # un agente que lee archivos.
            "--allowed-tools", "",
            "--system-prompt", SYSTEM_NEUTRO,
            "--exclude-dynamic-system-prompt-sections",
            "--output-format", "json",
        ]

    def complete(self, prompt: str) -> str:
        ultimo = None
        for intento in range(REINTENTOS):
            try:
                return self._una_llamada(prompt)
            except ClaudeCliError as exc:
                ultimo = exc
                if intento < REINTENTOS - 1:
                    time.sleep(ESPERA_ENTRE_REINTENTOS)
        raise ultimo

    def _una_llamada(self, prompt: str) -> str:
        try:
            r = subprocess.run(
                self._comando(), input=prompt, capture_output=True, text=True,
                encoding="utf-8", errors="replace", cwd=str(self._caja),
                timeout=self.config.timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            raise ClaudeCliError(
                f"el CLI no respondió en {self.config.timeout_seconds}s") from exc

        if r.returncode != 0:
            # stdout también: con --output-format json el CLI escribe ahí su
            # error aunque salga con código 1, y solo mirar stderr dejaba
            # mensajes vacíos imposibles de diagnosticar (decisions/0073).
            detalle = (r.stderr or "").strip() or (r.stdout or "").strip() or "sin detalle"
            raise ClaudeCliError(
                f"el CLI salió con código {r.returncode}: {detalle[:300]}")

        try:
            d = json.loads(r.stdout)
        except json.JSONDecodeError as exc:
            raise ClaudeCliError(
                f"respuesta ilegible del CLI: {r.stdout[:300]!r}") from exc

        if d.get("is_error"):
            raise ClaudeCliError(f"el CLI reportó error: {str(d.get('result'))[:300]}")

        u = d.get("usage") or {}
        # Los tres suman el coste real: el CLI cachea su system prompt, así que
        # `input_tokens` por sí solo mide una fracción minúscula.
        self.usage.add(
            (u.get("input_tokens") or 0)
            + (u.get("cache_creation_input_tokens") or 0)
            + (u.get("cache_read_input_tokens") or 0),
            u.get("output_tokens") or 0,
            # Por separado, porque cada tipo tiene otro precio, más el costo que calcula
            # el propio CLI (decisions/0183, 0185). La suma de arriba no cambia.
            detalle={
                "fresh_input_tokens": u.get("input_tokens") or 0,
                "cache_creation_tokens": u.get("cache_creation_input_tokens") or 0,
                "cache_read_tokens": u.get("cache_read_input_tokens") or 0,
                "cost_usd": float(d.get("total_cost_usd") or 0.0),
            },
        )

        texto = d.get("result")
        if not isinstance(texto, str):
            raise ClaudeCliError(f"el CLI no devolvió texto: {str(d)[:300]}")
        return texto
