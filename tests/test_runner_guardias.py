"""Un brazo no escribe en la fábrica (decisions/0093, 0097, 0104)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "run_piloto_claude.py"


def _correr(tmp_path, *args):
    """Corre el script con cwd aislado en `tmp_path`.

    `--experiment-dir` por defecto es relativo ('experiment-claude'), así que
    sin aislar el cwd el proceso hijo resolvería contra la carpeta de fábrica
    REAL del checkout de quien corra el test, no contra un directorio
    descartable. Con `cwd=tmp_path` esa ruta relativa cae siempre dentro de un
    directorio temporal, en cualquier máquina."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, text=True, timeout=120, cwd=tmp_path, env=env)


def _correr_sin_claude(tmp_path, *args):
    """Como `_correr`, pero además sin el binario `claude` alcanzable.

    Sirve para probar que la guardia de fábrica DEJA PASAR un modo (no corta
    con `ap.error`) sin de verdad correr una sesión contra el CLI real: el
    PATH del hijo se reduce a la carpeta del propio intérprete (el venv), así
    que `shutil.which("claude")` no lo encuentra sea cual sea la máquina —no
    alcanza con descontar una entrada del PATH heredado, que es específica de
    quien corre el test. `ClaudeCliClient.__init__` corta entonces con
    `ClaudeCliNoDisponible` apenas después de la guardia, antes de cualquier
    llamada real o de tocar `experiment-claude/` (init_db, logs, etc.)."""
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).resolve().parent)
    env["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, text=True, timeout=120, cwd=tmp_path, env=env)


class TestGuardiaDeDirectorio:
    def test_el_brazo_de_stop_no_puede_escribir_en_la_fabrica(self, tmp_path):
        r = _correr(tmp_path, "--stop", "declarado")
        assert r.returncode != 0
        assert "escribiría en la fábrica" in (r.stderr + r.stdout)

    def test_rechaza_un_modo_de_stop_inventado(self, tmp_path):
        r = _correr(tmp_path, "--stop", "con_trailing")
        assert r.returncode != 0


class TestGuardiaDeFabricaParaMemoria:
    """`v2` es una excepción declarada a decisions/0091 (0148, Tarea 3): SÍ
    puede escribir en la fábrica porque es la continuación de `completa`, no
    un brazo de ablation que se compare contra la serie. `solo_terreno` no
    está implementado y sigue rechazado ahí, igual que antes."""

    def test_v2_se_acepta_en_la_carpeta_de_la_fabrica(self, tmp_path):
        r = _correr_sin_claude(tmp_path, "--memoria", "v2")
        assert "escribiría en la fábrica" not in (r.stderr + r.stdout)
        assert r.returncode != 0
        assert "ClaudeCliNoDisponible" in r.stderr

    def test_solo_terreno_se_rechaza_en_la_carpeta_de_la_fabrica(self, tmp_path):
        r = _correr(tmp_path, "--memoria", "solo_terreno")
        assert r.returncode != 0
        assert "escribiría en la fábrica" in (r.stderr + r.stdout)

    def test_completa_se_sigue_aceptando_en_la_carpeta_de_la_fabrica(self, tmp_path):
        r = _correr_sin_claude(tmp_path, "--memoria", "completa")
        assert "escribiría en la fábrica" not in (r.stderr + r.stdout)
        assert r.returncode != 0
        assert "ClaudeCliNoDisponible" in r.stderr


class TestGuardiaResistidaARutaEquivalente:
    """La comparación original era por string exacto contra
    `ap.get_default("experiment_dir")` ('experiment-claude'), así que
    cualquier ruta equivalente en disco pero distinta como texto -una barra
    final, un './' adelante- evadía la guardia. Se corrigió comparando por
    `Path(...).resolve()`; estos tests fijan esa evasión concreta para que no
    vuelva a colarse si alguien 'simplifica' la comparación de nuevo."""

    @pytest.mark.parametrize("eje, valor_no_por_defecto", [
        ("--memoria", "sin_memoria"),
        ("--debate", "arbitrado"),
        ("--stop", "declarado"),
    ])
    @pytest.mark.parametrize("ruta_equivalente", [
        "experiment-claude/",
        "./experiment-claude",
    ])
    def test_ruta_equivalente_con_barra_o_punto_no_evade_la_guardia(
            self, tmp_path, eje, valor_no_por_defecto, ruta_equivalente):
        r = _correr(tmp_path, eje, valor_no_por_defecto, "--experiment-dir", ruta_equivalente)
        assert r.returncode != 0
        assert "escribiría en la fábrica" in (r.stderr + r.stdout)


class TestGuardiaDelAsignador:
    """H3 (decisions/0185): el asignador lee el mapa de la memoria v2 y es una
    condición nueva, así que estrena directorio."""

    def test_thompson_sin_memoria_v2_se_rechaza(self, tmp_path):
        r = _correr(tmp_path, "--asignador", "thompson", "--experiment-dir", "exp-a2")
        assert r.returncode != 0
        assert "necesita --memoria v2" in (r.stderr + r.stdout)

    def test_thompson_no_puede_escribir_en_la_fabrica(self, tmp_path):
        r = _correr(tmp_path, "--asignador", "thompson", "--memoria", "v2")
        assert r.returncode != 0
        assert "escribiría en la fábrica" in (r.stderr + r.stdout)

    def test_thompson_con_v2_en_su_directorio_pasa_la_guardia(self, tmp_path):
        r = _correr_sin_claude(tmp_path, "--asignador", "thompson", "--memoria", "v2",
                               "--experiment-dir", "exp-a2")
        assert "escribiría en la fábrica" not in (r.stderr + r.stdout)
        assert "necesita --memoria v2" not in (r.stderr + r.stdout)
