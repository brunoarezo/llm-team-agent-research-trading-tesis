"""El driver lanza el CLI aislado, guarda el stream y lee el último `result`."""
import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import pytest

from mesa import driver
from mesa.driver import (AislamientoRoto, ConfigLider, CuotaAgotada, comando_lider,
                         entorno_limpio, lanzar_lider)
from team_agent.llm.claude_cli import ClaudeCliNoDisponible

CFG = ConfigLider(modelo="claude-opus-5", mcp_url="http://127.0.0.1:1/mcp",
                  agentes_json='{"investigador":{}}', system_prompt="SYS", json_schema={"type": "object"},
                  max_turnos=5, timeout_s=30, binario="C:/x/claude.exe")

INIT = {"type": "system", "subtype": "init", "session_id": "S1",
        "tools": ["Task", "StructuredOutput", "mcp__laboratorio__consultar_memoria"],
        "mcp_servers": [{"name": "laboratorio", "status": "connected"}],
        "agents": ["claude", "Explore", "general-purpose", "Plan", "statusline-setup",
                   "investigador", "esceptico_estadistico", "esceptico_operativo", "forense"]}
INFORME = {"plan_inicial": "p", "resumen": "r", "envios": [], "descartadas_antes_del_laboratorio": [],
           "parada": "sin_hipotesis"}


def _result(**kw):
    base = {"type": "result", "subtype": "success", "is_error": False, "num_turns": 3,
            "session_id": "S1", "usage": {"input_tokens": 4, "cache_creation_input_tokens": 100,
                                          "cache_read_input_tokens": 50, "output_tokens": 20},
            "structured_output": INFORME, "result": "ok"}
    base.update(kw)
    return base


def _fuente_bloqueante(extra=()):
    """Emite INIT y `extra`, después se cuelga hasta que `terminate()` marque
    al proceso — simula un hijo que no cierra stdout por su cuenta."""
    def fuente(inst):
        yield json.dumps(INIT) + "\n"
        for ev in extra:
            yield json.dumps(ev) + "\n"
        while not inst.terminado:
            time.sleep(0.01)
        return
    return fuente


class FalsoPopen:
    """Emite líneas guionizadas por stdout y recuerda el comando y el stdin."""
    instancias = []
    fuente = None  # opcional: callable(self) -> generador de líneas de stdout
    stderr_lineas: list = []
    cuelga = False

    def __init__(self, cmd, stdin=None, stdout=None, stderr=None, cwd=None, env=None, text=None,
                 encoding=None, errors=None):
        self.cmd, self.cwd, self.env = cmd, cwd, env
        self.entrada = ""
        self.terminado = False
        self.matado = False
        self.returncode = 0
        self._agotado = False
        self._espero_una_vez = False
        FalsoPopen.instancias.append(self)
        self.stdin = self
        gen = FalsoPopen.fuente(self) if FalsoPopen.fuente else (
            json.dumps(e) + "\n" for e in FalsoPopen.eventos)
        self.stdout = self._envolver(gen)
        self.stderr = iter(list(FalsoPopen.stderr_lineas))

    def _envolver(self, gen):
        for linea in gen:
            yield linea
        self._agotado = True

    def write(self, s): self.entrada += s
    def close(self): pass

    def wait(self, timeout=None):
        if FalsoPopen.cuelga and not self._espero_una_vez:
            self._espero_una_vez = True
            raise subprocess.TimeoutExpired(cmd=str(self.cmd), timeout=timeout or 0)
        return self.returncode

    def terminate(self): self.terminado = True
    def kill(self): self.terminado = True; self.matado = True

    def poll(self):
        return self.returncode if (self.terminado or self._agotado) else None


@pytest.fixture
def popen():
    FalsoPopen.instancias.clear()
    FalsoPopen.eventos = [INIT, _result()]
    FalsoPopen.fuente = None
    FalsoPopen.stderr_lineas = []
    FalsoPopen.cuelga = False
    return FalsoPopen


PROMPT_PATH = Path("C:/x/system_prompt.txt")


class TestComando:
    def test_flags_de_aislamiento(self):
        cmd = comando_lider(CFG, "abc", resume=False, system_prompt_path=PROMPT_PATH)
        s = " ".join(cmd)
        assert cmd[0] == "C:/x/claude.exe" and "-p" in cmd
        assert "--session-id abc" in s and "--resume" not in s
        assert "--strict-mcp-config" in s and "--setting-sources " in s
        assert "--tools Agent" in s and "--allowedTools Agent,mcp__laboratorio__*" in s
        assert "Agent(Explore)" in s and "Read" in s and "PowerShell" in s
        assert "--exclude-dynamic-system-prompt-sections" in s
        assert "--system-prompt-file" in s and "--system-prompt " not in s
        assert str(PROMPT_PATH) in s
        assert "--output-format stream-json" in s and "--forward-subagent-text" in s
        assert "--max-turns 5" in s and "--model claude-opus-5" in s
        negadas = cmd[cmd.index("--disallowedTools") + 1]
        assert "Agent(Explore)" in negadas and "Read" in negadas and "PowerShell" in negadas

    def test_reanudar_repite_el_aislamiento(self):
        cmd = comando_lider(CFG, "abc", resume=True, system_prompt_path=PROMPT_PATH)
        s = " ".join(cmd)
        assert "--resume abc" in s and "--session-id" not in s
        assert "--tools Agent" in s and "--strict-mcp-config" in s
        assert "--system-prompt-file" in s and str(PROMPT_PATH) in s

    def test_entorno_sin_variables_claude(self, monkeypatch):
        monkeypatch.setenv("CLAUDECODE", "1")
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "x")
        monkeypatch.setenv("PATH", "p")
        e = entorno_limpio()
        assert "CLAUDECODE" not in e and "CLAUDE_CODE_SESSION_ID" not in e
        assert e["PATH"] == "p"

    def test_las_herramientas_mcp_tienen_el_plazo_de_un_envio_entero(self):
        # Un envío atraviesa Coder, Optimizer, gates, Challenger, Evaluator y
        # Risk Manager: el plazo por defecto del CLI lo cortaría por la mitad.
        e = entorno_limpio()
        assert e["MCP_TOOL_TIMEOUT"] == "5400000"
        # Y el corte por inactividad (300 s por defecto) también: en el humo
        # abortó un envío de cinco minutos y el Líder cerró sin su resultado.
        assert e["CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT"] == "5400000"
        cmd = comando_lider(CFG, "abc", resume=False, system_prompt_path=PROMPT_PATH)
        servidores = json.loads(cmd[cmd.index("--mcp-config") + 1])["mcpServers"]
        assert servidores["laboratorio"]["timeout"] == 5400000

    def test_la_linea_completa_no_pasa_el_limite_de_windows(self):
        # CreateProcess en Windows corta en 32.767 caracteres: con los
        # agentes reales, el schema real y una URL de MCP realista, la línea
        # entera tiene que entrar con margen (decisions/0161).
        from mesa.agentes import SYSTEM_LIDER, agentes_json
        from mesa.informe import JSON_SCHEMA

        cfg_real = replace(CFG, agentes_json=agentes_json(),
                           system_prompt=SYSTEM_LIDER, json_schema=JSON_SCHEMA,
                           mcp_url="http://127.0.0.1:54231/mcp")
        cmd = comando_lider(cfg_real, "01234567-89ab-cdef-0123-456789abcdef",
                            resume=False, system_prompt_path=PROMPT_PATH)
        linea = subprocess.list2cmdline(cmd)
        assert len(linea) < 30_000, f"línea de {len(linea)} caracteres"


class TestLanzar:
    def test_guarda_el_transcript_y_parsea_el_informe(self, popen, tmp_path):
        tr = tmp_path / "s001.jsonl"
        r = lanzar_lider(CFG, "hola", tr, "abc", popen=popen)
        assert r.termino == "ok" and r.informe.parada == "sin_hipotesis"
        assert r.session_id == "S1" and r.num_turns == 3
        assert r.usage["input_tokens"] == 4 + 100 + 50 and r.usage["output_tokens"] == 20
        assert len(tr.read_text(encoding="utf-8").splitlines()) == 2
        assert popen.instancias[0].entrada == "hola"
        assert popen.instancias[0].cwd is not None

    def test_el_archivo_del_prompt_va_con_ruta_absoluta(self, popen, tmp_path, monkeypatch):
        # El CLI corre con cwd en la caja: una ruta relativa al cwd del runner
        # no la encuentra ("System prompt file not found", humo v2 del 2026-10-03).
        monkeypatch.chdir(tmp_path)
        (tmp_path / "t").mkdir()
        lanzar_lider(CFG, "hola", Path("t/s001.jsonl"), "abc", popen=popen)
        cmd = popen.instancias[0].cmd
        ruta = Path(cmd[cmd.index("--system-prompt-file") + 1])
        assert ruta.is_absolute()
        assert ruta == (tmp_path / "t" / "s001.system_prompt.txt").resolve()

    def test_vale_el_ultimo_result(self, popen, tmp_path):
        popen.eventos = [INIT, _result(structured_output=None, result="sigo en segundo plano"),
                         _result()]
        r = lanzar_lider(CFG, "x", tmp_path / "t.jsonl", "abc", popen=popen)
        assert r.informe is not None

    def test_cuota_agotada_se_propaga(self, popen, tmp_path):
        popen.eventos = [INIT, _result(is_error=True, structured_output=None,
                                       result="You've hit your usage limit")]
        with pytest.raises(CuotaAgotada):
            lanzar_lider(CFG, "x", tmp_path / "t.jsonl", "abc", popen=popen)

    def test_max_turns(self, popen, tmp_path):
        popen.eventos = [INIT, _result(subtype="error_max_turns", structured_output=None)]
        r = lanzar_lider(CFG, "x", tmp_path / "t.jsonl", "abc", popen=popen)
        assert r.termino == "max_turns" and r.informe is None

    def test_un_agente_integrado_desconocido_aborta(self, popen, tmp_path):
        init = dict(INIT); init["agents"] = INIT["agents"] + ["intruso"]
        popen.eventos = [init, _result()]
        with pytest.raises(AislamientoRoto):
            lanzar_lider(CFG, "x", tmp_path / "t.jsonl", "abc", popen=popen)
        assert popen.instancias[0].terminado

    def test_una_herramienta_de_archivo_aborta(self, popen, tmp_path):
        init = dict(INIT); init["tools"] = INIT["tools"] + ["Read"]
        popen.eventos = [init, _result()]
        with pytest.raises(AislamientoRoto):
            lanzar_lider(CFG, "x", tmp_path / "t.jsonl", "abc", popen=popen)
        assert popen.instancias[0].terminado

    def test_sin_result_es_error(self, popen, tmp_path):
        popen.eventos = [INIT]
        r = lanzar_lider(CFG, "x", tmp_path / "t.jsonl", "abc", popen=popen)
        assert r.termino == "error" and r.informe is None


class TestCicloDeVida:
    """Timeout contra un hijo colgado, stderr y el `wait` que no vuelve
    (ronda 1 de revisión de la Task 8)."""

    def test_timeout_corta_al_hijo_colgado(self, popen, tmp_path):
        FalsoPopen.fuente = _fuente_bloqueante()
        cfg = replace(CFG, timeout_s=0.05)
        r = lanzar_lider(cfg, "x", tmp_path / "t.jsonl", "abc", popen=popen)
        assert r.termino == "timeout"
        assert popen.instancias[0].terminado

    def test_un_result_valido_gana_al_timeout(self, popen, tmp_path):
        FalsoPopen.fuente = _fuente_bloqueante([_result()])
        cfg = replace(CFG, timeout_s=0.05)
        r = lanzar_lider(cfg, "x", tmp_path / "t.jsonl", "abc", popen=popen)
        assert r.termino == "ok"
        assert r.informe is not None

    def test_hijo_terco_termina_con_kill_sin_lanzar(self, popen, tmp_path):
        FalsoPopen.fuente = _fuente_bloqueante()
        FalsoPopen.cuelga = True
        cfg = replace(CFG, timeout_s=0.05)
        r = lanzar_lider(cfg, "x", tmp_path / "t.jsonl", "abc", popen=popen)
        assert r.termino == "timeout"
        assert popen.instancias[0].matado

    def test_stderr_se_drena_a_un_archivo_aparte(self, popen, tmp_path):
        FalsoPopen.stderr_lineas = ["algo salió mal\n", "otra línea"]
        tr = tmp_path / "s001.jsonl"
        lanzar_lider(CFG, "x", tr, "abc", popen=popen)
        log = tr.with_suffix(".stderr.log")
        assert log.exists()
        assert log.read_text(encoding="utf-8").splitlines() == ["algo salió mal", "otra línea"]


def test_binario_prefiere_el_exe_al_cmd(monkeypatch, tmp_path):
    exe = tmp_path / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
    exe.parent.mkdir(parents=True); exe.write_text("")
    monkeypatch.setattr("shutil.which", lambda _: str(tmp_path / "claude.CMD"))
    assert driver.binario_claude() == str(exe)


def test_binario_sin_exe_junto_al_cmd_avisa(monkeypatch, tmp_path):
    monkeypatch.setattr("shutil.which", lambda _: str(tmp_path / "claude.CMD"))
    with pytest.raises(ClaudeCliNoDisponible):
        driver.binario_claude()
