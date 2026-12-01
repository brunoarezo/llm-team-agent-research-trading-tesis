"""El conductor del ciclo de verificación (decisions/0059)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from team_agent.mt5 import verificar


class TestSimbolosDelBroker:
    """`sp500` en el repo es `US500` en IC Markets. Un símbolo mal emparejado
    produce una etapa 2 que corre, da números y describe otro activo."""

    def test_estan_los_cinco_instrumentos_de_las_aprobadas(self):
        assert set(verificar.SIMBOLOS_BROKER) >= {
            "sp500", "ndx", "xauusd", "usdjpy", "xtiusd"}

    def test_ninguno_se_mapea_a_si_mismo_por_descuido(self):
        """sp500->US500 y ndx->USTEC: si alguno quedara igual, sería señal de
        que se copió la clave en vez de buscar el símbolo."""
        assert verificar.SIMBOLOS_BROKER["sp500"] == "US500"
        assert verificar.SIMBOLOS_BROKER["ndx"] == "USTEC"

    def test_el_nombre_custom_no_choca_con_el_del_broker(self):
        for nuestro, suyo in verificar.SIMBOLOS_BROKER.items():
            assert verificar.nombre_custom(nuestro, "2h") != suyo

    def test_el_nombre_custom_separa_los_timeframes(self):
        """Dos timeframes del mismo instrumento no pueden compartir símbolo:
        el tester cachea la historia por nombre y le sirve a uno las barras
        del otro sin avisar (decisions/0074)."""
        assert (verificar.nombre_custom("sp500", "2h")
                != verificar.nombre_custom("sp500", "4h"))


class TestLaPuerta:
    def _resultado(self, emparejadas, salida):
        return verificar.Resultado(
            strategy_id="X", nombre="n", symbol="xauusd", timeframe="4h",
            n_python=100, n_etapa1=100, n_etapa2=90,
            pct_emparejadas=emparejadas, pct_salida=salida,
            diagnostico=None, metricas={})

    def test_pasa_con_todo_al_cien(self):
        assert self._resultado(1.0, 1.0).pasa_la_puerta

    def test_pasa_justo_en_el_umbral(self):
        assert self._resultado(0.99, 0.99).pasa_la_puerta

    def test_no_pasa_si_falla_el_emparejamiento(self):
        assert not self._resultado(0.98, 1.0).pasa_la_puerta

    def test_no_pasa_si_falla_la_barra_de_salida(self):
        """Un experto puede acertar el Sharpe compensando errores: entrar tarde
        en unas y temprano en otras."""
        assert not self._resultado(1.0, 0.98).pasa_la_puerta


class TestLeerLasOperaciones:
    def test_sin_csv_devuelve_vacio(self, tmp_path):
        """El experto puede no llegar a escribir: eso no debe reventar el
        ciclo, tiene que verse como cero operaciones."""
        idx = pd.date_range("2022-01-01", periods=10, freq="h")
        assert verificar._operaciones_mt5(tmp_path / "no_existe.csv", idx) == []

    def test_lee_y_normaliza_al_capital_base(self, tmp_path):
        idx = pd.date_range("2022-01-01", periods=10, freq="4h")
        csv = tmp_path / "t.csv"
        csv.write_text(
            "n,direccion,barra_ejecucion_entrada,precio_entrada,"
            "barra_ejecucion_salida,precio_salida,tamano\n"
            "0,largo,2022.01.01 04:00,100.0,2022.01.01 12:00,110.0,1000.0\n",
            encoding="utf-8")
        ops = verificar._operaciones_mt5(csv, idx)
        assert len(ops) == 1
        assert ops[0].direccion == "largo"
        # El tamaño se reescala desde el depósito del tester al capital base.
        assert ops[0].tamano < 1000.0

    def test_la_barra_de_senal_retrocede_una_posicion(self, tmp_path):
        """En MT5 el timestamp es el de EJECUCIÓN; la señal es la barra
        anterior. Sin esto habría desfase de 1 en el 100% de las operaciones."""
        idx = pd.date_range("2022-01-01", periods=10, freq="4h")
        csv = tmp_path / "t.csv"
        csv.write_text(
            "n,direccion,barra_ejecucion_entrada,precio_entrada,"
            "barra_ejecucion_salida,precio_salida,tamano\n"
            "0,largo,2022.01.01 04:00,100.0,2022.01.01 12:00,110.0,1000.0\n",
            encoding="utf-8")
        op = verificar._operaciones_mt5(csv, idx)[0]
        assert op.barra_ejecucion_entrada == pd.Timestamp("2022-01-01 04:00")
        assert op.barra_senal_entrada == pd.Timestamp("2022-01-01 00:00")


class TestCoberturaDelMapaDeSimbolos:
    """Cada aprobada necesita su símbolo del bróker para la etapa 2. Sin él,
    `SIMBOLOS_BROKER[symbol]` revienta con KeyError a mitad del barrido, después
    de haber corrido la etapa 1 entera."""

    def test_estan_los_instrumentos_de_las_aprobadas(self):
        from pathlib import Path

        from team_agent.mt5 import seleccion
        from team_agent.persistence.db import connect

        bases = [b for b in ("experiment", "experiment-claude")
                 if (Path(b) / "experiment.db").exists()]
        if not bases:
            pytest.skip("sin bases del experimento en este entorno")
        symbols = set()
        for b in bases:
            symbols |= {a.symbol for a in seleccion.aprobadas(
                connect(f"{b}/experiment.db"), Path(b))}
        faltan = symbols - set(verificar.SIMBOLOS_BROKER)
        assert not faltan, f"aprobadas sin símbolo de bróker: {sorted(faltan)}"

    def test_el_dax_no_se_llama_como_uno_esperaria(self):
        """GER40 y GDAXI no existen en este bróker; el DAX es DE40."""
        assert verificar.SIMBOLOS_BROKER["gdaxi"] == "DE40"
