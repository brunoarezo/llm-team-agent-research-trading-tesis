"""El driver del terminal: rutas, .ini del tester e instalación de fuentes.

Compilar y correr el tester necesitan MT5 y van marcados. Lo que sí se prueba
sin abrirlo es todo lo que se puede equivocar en silencio: un `.ini` con el
modelo de ejecución equivocado corre igual y da otros números.
"""

from __future__ import annotations

import pandas as pd
import pytest

from team_agent.mt5.terminal import (
    MODELO_SOLO_APERTURAS,
    PERIODOS_MQL5,
    Terminal,
    ini_tester,
    instalar_fuentes,
)


@pytest.fixture
def terminal_falso(tmp_path):
    exe = tmp_path / "prog" / "terminal64.exe"
    editor = tmp_path / "prog" / "MetaEditor64.exe"
    datos = tmp_path / "datos"
    for p in (exe, editor):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    (datos / "MQL5").mkdir(parents=True)
    return Terminal(nombre="prueba", exe=exe, metaeditor=editor, datos=datos)


class TestIniDelTester:
    def _ini(self, **extra):
        base = {
            "experto": "MEAN_sp500_4h_abc",
            "simbolo": "SP500_TESIS",
            "timeframe": "4h",
            "desde": pd.Timestamp("2018-01-01"),
            "hasta": pd.Timestamp("2022-03-01"),
            "informe": "informe",
            "parametros": {"trend_len": 218, "atr_mult": 1.6},
        }
        base.update(extra)
        return ini_tester(**base)

    def test_usa_el_modelo_de_solo_aperturas(self):
        """Es la semántica del motor: decidir al cierre, ejecutar en la apertura."""
        assert f"Model={MODELO_SOLO_APERTURAS}" in self._ini()

    def test_el_periodo_va_en_la_nomenclatura_de_mql5(self):
        assert "Period=H4" in self._ini()
        assert "Period=M15" in self._ini(timeframe="15min")

    def test_las_fechas_van_en_el_formato_de_mt5(self):
        ini = self._ini()
        assert "FromDate=2018.01.01" in ini
        assert "ToDate=2022.03.01" in ini

    def test_los_parametros_van_en_su_propia_seccion(self):
        ini = self._ini()
        cuerpo = ini.split("[TesterInputs]")[1]
        assert "trend_len=218" in cuerpo
        assert "atr_mult=1.6" in cuerpo

    def test_los_decimales_no_salen_en_notacion_cientifica(self):
        ini = self._ini(parametros={"tiny": 0.0000123})
        assert "e-" not in ini.lower()

    def test_cierra_el_terminal_al_terminar(self):
        """Sin esto la corrida queda colgada esperando a un humano."""
        assert "ShutdownTerminal=1" in self._ini()

    def test_no_es_una_optimizacion(self):
        """Optimization=1 correría el espacio entero en vez de un backtest."""
        assert "Optimization=0" in self._ini()

    def test_timeframe_no_soportado_es_error(self):
        with pytest.raises(ValueError, match="[Tt]imeframe"):
            self._ini(timeframe="1d")

    def test_todos_los_timeframes_del_repo_tienen_traduccion(self):
        from team_agent.data.market_data import TIMEFRAMES

        assert set(TIMEFRAMES) <= set(PERIODOS_MQL5)


class TestInstalarFuentes:
    def test_copia_el_arbol_mql5_a_la_carpeta_de_datos(self, terminal_falso, tmp_path):
        origen = tmp_path / "mql5"
        (origen / "Include").mkdir(parents=True)
        (origen / "Experts").mkdir(parents=True)
        (origen / "Include" / "TesisArnes.mqh").write_text("// arnes", encoding="utf-8")
        (origen / "Experts" / "X.mq5").write_text("// ea", encoding="utf-8")

        instalar_fuentes(terminal_falso, origen)

        destino = terminal_falso.datos / "MQL5"
        assert (destino / "Include" / "TesisArnes.mqh").read_text(encoding="utf-8") == "// arnes"
        assert (destino / "Experts" / "X.mq5").exists()

    def test_sobrescribe_la_version_vieja(self, terminal_falso, tmp_path):
        """El repo es la fuente de verdad; nunca se edita en la carpeta de datos."""
        origen = tmp_path / "mql5"
        (origen / "Include").mkdir(parents=True)
        arnes = origen / "Include" / "TesisArnes.mqh"

        arnes.write_text("v1", encoding="utf-8")
        instalar_fuentes(terminal_falso, origen)
        arnes.write_text("v2", encoding="utf-8")
        instalar_fuentes(terminal_falso, origen)

        instalado = terminal_falso.datos / "MQL5" / "Include" / "TesisArnes.mqh"
        assert instalado.read_text(encoding="utf-8") == "v2"


class TestTerminal:
    def test_conoce_donde_deja_los_archivos_el_ea(self, terminal_falso):
        """El EA escribe el CSV en MQL5/Files; el tester, en su propia carpeta."""
        assert terminal_falso.archivos.name == "Files"
        assert terminal_falso.archivos.parent.name == "MQL5"

    def test_exige_que_los_ejecutables_existan(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            Terminal(
                nombre="fantasma",
                exe=tmp_path / "no-esta.exe",
                metaeditor=tmp_path / "tampoco.exe",
                datos=tmp_path,
            ).verificar()
