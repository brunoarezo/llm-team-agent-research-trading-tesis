"""El CSV que consumen los notebooks.

Formato largo, una fila por operación, con columnas que dicen de dónde viene:
así el notebook compara con un `groupby` en vez de reestructurar nada.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from team_agent.mt5.conciliar import Operacion, conciliar
from team_agent.mt5.exportar import (
    COLUMNAS_METRICAS,
    COLUMNAS_TRADES,
    Corrida,
    escribir,
    tabla_metricas,
    tabla_trades,
)
from team_agent.mt5.seleccion import Aprobada

IDX = pd.date_range("2020-01-01", periods=60, freq="4h", name="timestamp")


def _ohlcv() -> pd.DataFrame:
    precio = pd.Series(100 + np.arange(len(IDX)) * 0.5, index=IDX, dtype=float)
    return pd.DataFrame(
        {"open": precio, "high": precio * 1.001, "low": precio * 0.999,
         "close": precio, "volume": 1.0},
        index=IDX,
    )


def _estrategia() -> Aprobada:
    return Aprobada(
        id="MEAN_sp500_4h_abc",
        nombre="Pullback RSI(2)",
        symbol="sp500",
        timeframe="4h",
        params={"trend_len": 218},
        code_file=None,
        team="kimi",
        session_num=7,
    )


def _op(n: int, i: int, j: int) -> Operacion:
    return Operacion(
        n=n,
        direccion="largo",
        barra_senal_entrada=IDX[i],
        barra_ejecucion_entrada=IDX[i + 1],
        precio_entrada=100.0 + (i + 1) * 0.5,
        barra_senal_salida=IDX[j],
        barra_ejecucion_salida=IDX[j + 1],
        precio_salida=100.0 + (j + 1) * 0.5,
        tamano=1.0,
    )


def _corrida(motor="python", etapa="mismos_datos", tramo="insample", ops=None) -> Corrida:
    return Corrida(
        estrategia=_estrategia(),
        motor=motor,
        etapa=etapa,
        tramo=tramo,
        operaciones=ops if ops is not None else [_op(0, 5, 8), _op(1, 12, 15)],
        ohlcv=_ohlcv(),
        fees=0.0001,
    )


class TestFormato:
    def test_las_columnas_son_las_declaradas_y_en_orden(self):
        df = tabla_trades([_corrida()])
        assert list(df.columns) == list(COLUMNAS_TRADES)

    def test_una_fila_por_operacion(self):
        df = tabla_trades([_corrida()])
        assert len(df) == 2

    def test_las_columnas_de_procedencia_van_llenas(self):
        df = tabla_trades([_corrida(motor="mt5", etapa="broker_real", tramo="outsample")])
        assert set(df["motor"]) == {"mt5"}
        assert set(df["etapa"]) == {"broker_real"}
        assert set(df["tramo"]) == {"outsample"}
        assert set(df["strategy_id"]) == {"MEAN_sp500_4h_abc"}
        assert set(df["timeframe"]) == {"4h"}

    def test_los_dos_motores_conviven_en_la_misma_tabla(self):
        df = tabla_trades([_corrida(motor="python"), _corrida(motor="mt5")])
        assert len(df) == 4
        assert set(df["motor"]) == {"python", "mt5"}

    def test_separa_barra_de_senal_de_barra_de_ejecucion(self):
        """Las dos columnas existen justamente para no volver a confundirlas."""
        df = tabla_trades([_corrida()])
        assert (df["barra_ejecucion_entrada"] > df["barra_senal_entrada"]).all()


class TestValores:
    def test_el_retorno_de_una_ganadora_es_positivo(self):
        df = tabla_trades([_corrida()])
        assert (df["retorno"] > 0).all()  # la serie sube siempre

    def test_el_coste_se_cobra_por_los_dos_lados(self):
        sin = tabla_trades([_corrida()]).assign()
        corrida = _corrida()
        corrida = Corrida(**{**corrida.__dict__, "fees": 0.0})
        gratis = tabla_trades([corrida])
        assert (sin["coste"] > 0).all()
        assert (gratis["coste"] == 0).all()
        assert (sin["pnl_neto"] < gratis["pnl_neto"]).all()

    def test_la_equity_avanza_con_cada_operacion(self):
        df = tabla_trades([_corrida()])
        assert df["equity_tras"].is_monotonic_increasing


class TestEmparejamiento:
    def test_anota_con_quien_empareja_cada_operacion(self):
        ops = [_op(0, 5, 8), _op(1, 12, 15)]
        mt5 = [_op(70, 5, 8), _op(71, 12, 15)]
        c = conciliar(ops, mt5, IDX)

        df = tabla_trades(
            [_corrida(ops=ops), _corrida(motor="mt5", ops=mt5)],
            conciliaciones={("MEAN_sp500_4h_abc", "mismos_datos", "insample"): c},
        )

        python = df[df["motor"] == "python"].sort_values("n")
        assert list(python["emparejada_con"]) == [70, 71]
        assert python["motivo_no_emparejada"].isna().all()

    def test_una_huerfana_queda_marcada_con_su_motivo(self):
        ops = [_op(0, 5, 8), _op(1, 12, 15)]
        mt5 = [_op(70, 5, 8)]
        c = conciliar(ops, mt5, IDX)

        df = tabla_trades(
            [_corrida(ops=ops), _corrida(motor="mt5", ops=mt5)],
            conciliaciones={("MEAN_sp500_4h_abc", "mismos_datos", "insample"): c},
        )

        huerfana = df[(df["motor"] == "python") & (df["n"] == 1)].iloc[0]
        assert pd.isna(huerfana["emparejada_con"])
        assert isinstance(huerfana["motivo_no_emparejada"], str)
        assert huerfana["motivo_no_emparejada"]

    def test_sin_conciliacion_la_columna_queda_vacia_sin_romper(self):
        df = tabla_trades([_corrida()])
        assert df["emparejada_con"].isna().all()


class TestMetricas:
    def test_una_fila_por_corrida_con_su_procedencia(self):
        df = tabla_metricas(
            [_corrida(motor="python"), _corrida(motor="mt5")],
            procedencia={"terminal": "Pepper", "broker": "Pepperstone",
                         "servidor": "Pepperstone-Demo", "fecha_corrida": "2026-08-28"},
        )
        assert list(df.columns) == list(COLUMNAS_METRICAS)
        assert len(df) == 2
        assert set(df["broker"]) == {"Pepperstone"}

    def test_sin_procedencia_es_error(self):
        """Dos corridas contra brókers distintos no son comparables."""
        with pytest.raises(ValueError, match="procedencia|broker"):
            tabla_metricas([_corrida()], procedencia={})


class TestValidacion:
    @pytest.mark.parametrize(
        "campo,valor",
        [("motor", "vectorbt"), ("etapa", "etapa1"), ("tramo", "todo")],
    )
    def test_valor_no_declarado_es_error(self, campo, valor):
        corrida = _corrida()
        corrida = Corrida(**{**corrida.__dict__, campo: valor})
        with pytest.raises(ValueError, match=campo):
            tabla_trades([corrida])


class TestDisco:
    def test_escribe_utf8_y_se_relee_igual(self, tmp_path):
        df = tabla_trades([_corrida()])
        destino = tmp_path / "trades.csv"

        escribir(df, destino)
        vuelta = pd.read_csv(destino, encoding="utf-8")

        assert list(vuelta.columns) == list(COLUMNAS_TRADES)
        assert len(vuelta) == len(df)

    def test_crea_el_directorio_si_no_existe(self, tmp_path):
        df = tabla_trades([_corrida()])
        destino = tmp_path / "no" / "existe" / "trades.csv"
        escribir(df, destino)
        assert destino.exists()
