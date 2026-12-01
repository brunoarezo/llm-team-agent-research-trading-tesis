"""Claude servido por el CLI, como modelo y no como agente (decisions/0057)."""
from __future__ import annotations

import json
import subprocess

import pytest

from team_agent.llm.claude_cli import (
    ClaudeCliClient, ClaudeCliError, ClaudeCliNoDisponible)
from team_agent.llm.client import LLMConfig


def salida(result="hola", usage=None, is_error=False):
    return json.dumps({
        "result": result, "is_error": is_error,
        "usage": usage if usage is not None else {
            "input_tokens": 2, "cache_creation_input_tokens": 7000,
            "cache_read_input_tokens": 31000, "output_tokens": 40},
    })


class FalsoRun:
    """Sustituye a subprocess.run y guarda con qué se le llamó."""

    def __init__(self, stdout="", returncode=0, stderr="", excepcion=None):
        self.stdout, self.returncode, self.stderr = stdout, returncode, stderr
        self.excepcion = excepcion
        self.cmd = self.input = self.cwd = self.timeout = None

    def __call__(self, cmd, **kw):
        self.cmd, self.input = cmd, kw.get("input")
        self.cwd, self.timeout = kw.get("cwd"), kw.get("timeout")
        if self.excepcion:
            raise self.excepcion
        return subprocess.CompletedProcess(cmd, self.returncode, self.stdout, self.stderr)


@pytest.fixture(autouse=True)
def sin_esperas(monkeypatch):
    """Los reintentos duermen 5s: en las pruebas no hace falta esperarlos."""
    monkeypatch.setattr("team_agent.llm.claude_cli.ESPERA_ENTRE_REINTENTOS", 0)


@pytest.fixture
def cliente(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/claude")
    return ClaudeCliClient("claude-opus-5", LLMConfig(timeout_seconds=120))


class TestSeComportaComoModeloYNoComoAgente:
    """El CLI es por defecto un agente con herramientas, memoria de proyecto y
    contexto del directorio. Nada de eso puede entrar o deja de ser comparable
    con una llamada a la API."""

    def test_corre_sin_herramientas(self, cliente, monkeypatch):
        falso = FalsoRun(salida())
        monkeypatch.setattr(subprocess, "run", falso)
        cliente.complete("p")
        i = falso.cmd.index("--allowed-tools")
        assert falso.cmd[i + 1] == "", "con herramientas leería archivos"

    def test_reemplaza_el_system_prompt_de_agente(self, cliente, monkeypatch):
        falso = FalsoRun(salida())
        monkeypatch.setattr(subprocess, "run", falso)
        cliente.complete("p")
        assert "--system-prompt" in falso.cmd
        assert "--exclude-dynamic-system-prompt-sections" in falso.cmd

    def test_corre_desde_un_directorio_vacio(self, cliente, monkeypatch):
        """`decisions/` y `ESTADO.md` dicen qué se aprobó y con qué métricas
        fuera de muestra. Un proceso que los leyera arrancaría contaminado con
        justo lo que la partición existe para ocultar."""
        falso = FalsoRun(salida())
        monkeypatch.setattr(subprocess, "run", falso)
        cliente.complete("p")
        assert "Tesis-TeamAgentIA" not in str(falso.cwd)

    def test_el_prompt_va_por_stdin(self, cliente, monkeypatch):
        """Como argumento, un prompt de miles de caracteres con comillas y
        saltos de línea se rompe en el shell."""
        falso = FalsoRun(salida())
        monkeypatch.setattr(subprocess, "run", falso)
        largo = 'Propón ideas.\n"comillas" y $variables\n' * 200
        cliente.complete(largo)
        assert falso.input == largo
        assert largo not in " ".join(falso.cmd)

    def test_pasa_el_modelo_pedido(self, cliente, monkeypatch):
        falso = FalsoRun(salida())
        monkeypatch.setattr(subprocess, "run", falso)
        cliente.complete("p")
        assert falso.cmd[falso.cmd.index("--model") + 1] == "claude-opus-5"


class TestContabilidad:
    def test_suma_la_cache_al_coste_de_entrada(self, cliente, monkeypatch):
        """El CLI cachea su system prompt: `input_tokens` por sí solo mide una
        fracción minúscula del coste real."""
        monkeypatch.setattr(subprocess, "run", FalsoRun(salida()))
        cliente.complete("p")
        assert cliente.usage.input_tokens == 2 + 7000 + 31000
        assert cliente.usage.output_tokens == 40
        assert cliente.usage.calls == 1

    def test_tolera_un_usage_incompleto(self, cliente, monkeypatch):
        monkeypatch.setattr(subprocess, "run", FalsoRun(salida(usage={})))
        cliente.complete("p")
        assert cliente.usage.input_tokens == 0


class TestFallos:
    def test_sin_binario_lo_dice_al_construirse(self, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda _: None)
        with pytest.raises(ClaudeCliNoDisponible, match="npm install"):
            ClaudeCliClient("claude-opus-5")

    def test_codigo_de_salida_distinto_de_cero(self, cliente, monkeypatch):
        monkeypatch.setattr(subprocess, "run", FalsoRun("", returncode=1, stderr="boom"))
        with pytest.raises(ClaudeCliError, match="boom"):
            cliente.complete("p")

    def test_respuesta_que_no_es_json(self, cliente, monkeypatch):
        monkeypatch.setattr(subprocess, "run", FalsoRun("no soy json"))
        with pytest.raises(ClaudeCliError, match="ilegible"):
            cliente.complete("p")

    def test_error_reportado_por_el_propio_cli(self, cliente, monkeypatch):
        monkeypatch.setattr(subprocess, "run",
                            FalsoRun(salida(result="limite alcanzado", is_error=True)))
        with pytest.raises(ClaudeCliError, match="limite alcanzado"):
            cliente.complete("p")

    def test_tiempo_agotado(self, cliente, monkeypatch):
        monkeypatch.setattr(subprocess, "run", FalsoRun(
            excepcion=subprocess.TimeoutExpired("claude", 120)))
        with pytest.raises(ClaudeCliError, match="120s"):
            cliente.complete("p")

    def test_respeta_el_timeout_configurado(self, cliente, monkeypatch):
        falso = FalsoRun(salida())
        monkeypatch.setattr(subprocess, "run", falso)
        cliente.complete("p")
        assert falso.timeout == 120


class TestBuildClient:
    def test_se_pide_por_nombre_de_proveedor(self, monkeypatch):
        from team_agent.llm.client import build_client

        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/claude")
        c = build_client("claude-cli", "claude-sonnet-5")
        assert isinstance(c, ClaudeCliClient)
        assert c.provider == "claude-cli"


class TestReintentaLosFallosTransitorios:
    """La sesión lanza cuatro ideas en paralelo, cada una invocando su propio
    `claude`, y alguno sale con código 1 sin escribir nada en stderr. Al
    repetir, funciona (decisions/0073)."""

    def test_un_fallo_transitorio_se_reintenta(self, cliente, monkeypatch):
        intentos = {"n": 0}

        def falla_una_vez(cmd, **kw):
            intentos["n"] += 1
            if intentos["n"] == 1:
                return subprocess.CompletedProcess(cmd, 1, "", "")
            return subprocess.CompletedProcess(cmd, 0, salida("bien"), "")

        monkeypatch.setattr(subprocess, "run", falla_una_vez)
        assert cliente.complete("p") == "bien"
        assert intentos["n"] == 2

    def test_se_rinde_tras_agotar_los_reintentos(self, cliente, monkeypatch):
        from team_agent.llm.claude_cli import REINTENTOS

        falso = FalsoRun("", returncode=1, stderr="roto")
        monkeypatch.setattr(subprocess, "run", falso)
        with pytest.raises(ClaudeCliError, match="roto"):
            cliente.complete("p")

    def test_un_error_sin_stderr_reporta_lo_que_haya_en_stdout(
            self, cliente, monkeypatch):
        """Solo mirar stderr dejaba mensajes vacíos imposibles de diagnosticar."""
        monkeypatch.setattr(subprocess, "run", FalsoRun(
            '{"is_error":true,"result":"limite de uso alcanzado"}',
            returncode=1, stderr=""))
        with pytest.raises(ClaudeCliError, match="limite de uso"):
            cliente.complete("p")

    def test_sin_nada_que_reportar_lo_dice(self, cliente, monkeypatch):
        monkeypatch.setattr(subprocess, "run", FalsoRun("", returncode=1, stderr=""))
        with pytest.raises(ClaudeCliError, match="sin detalle"):
            cliente.complete("p")
