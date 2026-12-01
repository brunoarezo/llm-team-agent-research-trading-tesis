"""Lanza el Líder: un `claude -p` aislado, con sesión persistente.

TRAMPAS VERIFICADAS EN EL SPIKE (2026-09-16)
- Hay que invocar el `claude.exe` real: el `claude.cmd` de npm pasa los
  argumentos por `%*` de cmd.exe y destroza las comillas del JSON.
- Los flags de aislamiento se repiten en CADA invocación, también al reanudar:
  `--resume` sin `--tools Agent` cargó todas las herramientas.
- El stream puede traer varios eventos `result` si un subagente quedó en
  segundo plano: vale el último.
- Los agentes integrados (Explore, general-purpose, ...) tienen shell. Se
  niegan uno a uno con `Agent(<nombre>)`; si aparece uno nuevo en `system/init`
  se aborta en vez de confiar.

RONDA 1 DE CORRECCIONES (revisión de la Task 8, 2026-09-16)
- `stderr` va por `subprocess.PIPE` pero nadie lo leía: un caño lleno cuelga
  al hijo hasta `timeout_s(p)`. Un hilo daemon lo drena a
  `<transcript>.stderr.log` desde el arranque.
- El timeout y el `result` final pueden llegar casi juntos: si ya hay un
  `result` válido cuando vence el reloj, gana el `result`, no el timeout.
- `proc.wait()` puede no volver nunca si el hijo no atiende a `terminate()`;
  se cubre con `kill()` de respaldo en cada punto donde se espera.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from mesa.agentes import AGENTES
from mesa.config import AGENTES_INTEGRADOS, HERRAMIENTAS_NEGADAS, MCP_TOOL_TIMEOUT_MS
from mesa.informe import InformeMesa
from team_agent.llm.claude_cli import ClaudeCliError, ClaudeCliNoDisponible, _caja
from team_agent.logging_setup import get_logger

HERRAMIENTAS_PERMITIDAS = ("Task", "StructuredOutput")
_CUOTA = re.compile(r"usage limit|rate limit|quota|limit reached|out of credits", re.I)

LOG = get_logger("mesa.driver")


class CuotaAgotada(ClaudeCliError):
    """La suscripción no da más. Se propaga siempre, como SinSaldo (0051)."""


class AislamientoRoto(RuntimeError):
    """`system/init` mostró una herramienta o un agente que no debería estar."""


@dataclass(frozen=True)
class ConfigLider:
    modelo: str
    mcp_url: str
    agentes_json: str
    system_prompt: str
    json_schema: dict
    max_turnos: int
    timeout_s: float
    binario: str | None = None


@dataclass
class ResultadoLider:
    session_id: str | None
    informe: InformeMesa | None
    usage: dict
    num_turns: int
    termino: Literal["ok", "timeout", "max_turns", "error"]
    transcript: Path
    agentes_vistos: list[str] = field(default_factory=list)


def binario_claude() -> str:
    cmd = shutil.which("claude")
    if not cmd:
        raise ClaudeCliNoDisponible("No hay binario `claude` en el PATH.")
    p = Path(cmd)
    if p.suffix.lower() in (".cmd", ".bat"):
        exe = p.parent / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
        if exe.exists():
            return str(exe)
        raise ClaudeCliNoDisponible(
            f"Se encontró `{cmd}` pero no el `claude.exe` real junto a él "
            "(el .cmd de npm destroza las comillas del JSON al invocarlo)."
        )
    return cmd


def entorno_limpio() -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE")}
    env["MCP_TOOL_TIMEOUT"] = str(MCP_TOOL_TIMEOUT_MS)
    # El CLI además corta una herramienta que no emite progreso en 300 s
    # (humo, sesión 4: un envío de 5 min abortado y el Líder sin resultado).
    env["CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT"] = str(MCP_TOOL_TIMEOUT_MS)
    return env


def comando_lider(cfg: ConfigLider, session_id: str, resume: bool, system_prompt_path: Path) -> list[str]:
    # El prompt del sistema va por archivo (en vez de `--system-prompt`): con
    # los agentes y el schema ya en la línea, la línea entera pasaba los
    # 32.767 caracteres que admite CreateProcess en Windows (decisions/0161).
    negadas = [f"Agent({a})" for a in AGENTES_INTEGRADOS] + list(HERRAMIENTAS_NEGADAS)
    cmd = [cfg.binario or binario_claude(), "-p", "--model", cfg.modelo]
    cmd += ["--resume", session_id] if resume else ["--session-id", session_id]
    cmd += [
        "--system-prompt-file", str(system_prompt_path),
        "--exclude-dynamic-system-prompt-sections",
        "--mcp-config", json.dumps({"mcpServers": {"laboratorio": {"type": "http", "url": cfg.mcp_url,
                                                        "timeout": MCP_TOOL_TIMEOUT_MS}}},
                                    ensure_ascii=False, separators=(",", ":")),
        "--strict-mcp-config",
        "--agents", cfg.agentes_json,
        "--tools", "Agent",
        "--allowedTools", "Agent,mcp__laboratorio__*",
        "--disallowedTools", ",".join(negadas),
        "--setting-sources", "",
        "--json-schema", json.dumps(cfg.json_schema, ensure_ascii=False, separators=(",", ":")),
        "--max-turns", str(cfg.max_turnos),
        "--output-format", "stream-json", "--verbose", "--forward-subagent-text",
    ]
    return cmd


def _verificar_init(ev: dict, proc) -> list[str]:
    tools = ev.get("tools") or []
    malas = [t for t in tools if t not in HERRAMIENTAS_PERMITIDAS and not t.startswith("mcp__laboratorio__")]
    agentes = ev.get("agents") or []
    propios = set(AGENTES)
    intrusos = [a for a in agentes if a not in propios and a not in AGENTES_INTEGRADOS]
    if malas or intrusos:
        proc.terminate()
        raise AislamientoRoto(f"herramientas fuera de lista: {malas}; agentes desconocidos: {intrusos}")
    return agentes


def _usage(u: dict) -> dict:
    u = u or {}
    return {"input_tokens": (u.get("input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0)
            + (u.get("cache_read_input_tokens") or 0),
            "output_tokens": u.get("output_tokens") or 0, "calls": 1}


def _drenar_stderr(proc, ruta: Path) -> None:
    """Vacía stderr para que el caño lleno no cuelgue al hijo; también deja
    su diagnóstico si murió antes de emitir el primer evento JSON."""
    try:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with ruta.open("a", encoding="utf-8") as f:
            for linea in proc.stderr:
                f.write(linea if linea.endswith("\n") else linea + "\n")
                f.flush()
    except Exception:  # noqa: BLE001 — drenar stderr no puede tirar abajo la sesión
        pass


def _cerrar(flujo) -> None:
    if flujo is None or getattr(flujo, "closed", False):
        return
    try:
        flujo.close()
    except Exception:  # noqa: BLE001 — el cierre es limpieza, no puede fallar la sesión
        pass


def lanzar_lider(cfg: ConfigLider, prompt: str, transcript: Path, session_id: str,
                 resume: bool = False, popen=subprocess.Popen) -> ResultadoLider:
    transcript.parent.mkdir(parents=True, exist_ok=True)
    # Se deja junto al transcript (no en `_caja()`, que es un directorio
    # compartido entre sesiones) para que dos Líderes en paralelo no se
    # pisen el archivo.
    # Absoluta: el CLI corre con cwd en la caja y no resolvería una ruta relativa.
    prompt_path = Path(transcript).with_suffix(".system_prompt.txt").resolve()
    prompt_path.write_text(cfg.system_prompt, encoding="utf-8")
    proc = popen(comando_lider(cfg, session_id, resume, prompt_path), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                 stderr=subprocess.PIPE, cwd=str(_caja()), env=entorno_limpio(), text=True,
                 encoding="utf-8", errors="replace")

    hilo_stderr = threading.Thread(target=_drenar_stderr, args=(proc, transcript.with_suffix(".stderr.log")),
                                   daemon=True)
    hilo_stderr.start()

    vencido = threading.Event()

    def _vence():
        vencido.set()
        proc.terminate()
    reloj = threading.Timer(cfg.timeout_s, _vence)
    reloj.daemon = True
    reloj.start()
    ultimo: dict | None = None
    agentes: list[str] = []
    try:
        proc.stdin.write(prompt)
        proc.stdin.close()
        with transcript.open("a", encoding="utf-8") as f:
            for linea in proc.stdout:
                f.write(linea if linea.endswith("\n") else linea + "\n")
                f.flush()
                try:
                    ev = json.loads(linea)
                except json.JSONDecodeError:
                    continue
                if ev.get("type") == "system" and ev.get("subtype") == "init":
                    agentes = _verificar_init(ev, proc)
                elif ev.get("type") == "result":
                    ultimo = ev
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    finally:
        reloj.cancel()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        hilo_stderr.join(timeout=5)
        for flujo in (proc.stdin, proc.stdout, proc.stderr):
            _cerrar(flujo)
        try:
            prompt_path.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001 — borrar el prompt no puede fallar la sesión
            pass

    if vencido.is_set() and ultimo is None:
        return ResultadoLider(session_id, None, _usage(ultimo.get("usage")) if ultimo else {},
                              int(ultimo.get("num_turns") or 0) if ultimo else 0,
                              "timeout", transcript, agentes)
    if ultimo is None:
        return ResultadoLider(session_id, None, {}, 0, "error", transcript, agentes)
    if ultimo.get("is_error") and _CUOTA.search(str(ultimo.get("result", ""))):
        raise CuotaAgotada(str(ultimo.get("result"))[:300])
    termino: str = "ok"
    if ultimo.get("subtype") == "error_max_turns":
        termino = "max_turns"
    elif ultimo.get("is_error"):
        termino = "error"
    informe = None
    if ultimo.get("structured_output"):
        try:
            informe = InformeMesa.model_validate(ultimo["structured_output"])
        except Exception as exc:  # noqa: BLE001 — un informe mal formado no pierde la sesión
            LOG.error("informe inválido: %s", exc)
            informe = None
    return ResultadoLider(ultimo.get("session_id") or session_id, informe, _usage(ultimo.get("usage")),
                          int(ultimo.get("num_turns") or 0), termino, transcript, agentes)
