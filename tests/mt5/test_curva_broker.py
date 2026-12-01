"""La curva construida con el resultado que reporta MT5.

Es la única que puede ser la del bróker: incluye swap y comisión, que el P&L
reconstruido desde los precios no ve (decisions/0113).
"""

from __future__ import annotations

import pandas as pd
import pytest

from team_agent.mt5.curva_broker import (
    Cierre,
    cierres_desde_csv,
    curva_broker,
    descomposicion,
    resumen_broker,
)


IDX = pd.date_range("2020-01-01", periods=10, freq="4h", name="timestamp")


class TestCurva:
    def test_arranca_en_uno_y_cubre_el_indice(self):
        c = curva_broker([Cierre(IDX[3], 500.0)], IDX, deposito=1000.0)
        assert len(c) == len(IDX)
        assert c.index.equals(IDX)
        assert c.iloc[0] == pytest.approx(1.0)

    def test_el_resultado_se_aplica_en_su_barra_y_se_acumula(self):
        c = curva_broker(
            [Cierre(IDX[2], 100.0), Cierre(IDX[5], -50.0)], IDX, deposito=1000.0)
        assert c.iloc[1] == pytest.approx(1.00)
        assert c.iloc[2] == pytest.approx(1.10)
        assert c.iloc[4] == pytest.approx(1.10)
        assert c.iloc[5] == pytest.approx(1.05)
        assert c.iloc[-1] == pytest.approx(1.05)

    def test_varios_cierres_en_la_misma_barra_se_suman(self):
        """Un par cierra sus dos patas a la vez: son dos filas, una barra."""
        c = curva_broker(
            [Cierre(IDX[4], 30.0), Cierre(IDX[4], -10.0)], IDX, deposito=1000.0)
        assert c.iloc[4] == pytest.approx(1.02)

    def test_sin_cierres_es_plana(self):
        c = curva_broker([], IDX, deposito=1000.0)
        assert (c == 1.0).all()

    def test_un_cierre_fuera_del_indice_no_se_pierde_en_silencio(self):
        """Descartarlo daría una curva que no cuadra con las operaciones."""
        with pytest.raises(ValueError, match="fuera del índice"):
            curva_broker([Cierre(pd.Timestamp("2019-01-01"), 10.0)], IDX,
                         deposito=1000.0)

    def test_un_deposito_no_positivo_no_se_acepta(self):
        with pytest.raises(ValueError, match="positivo"):
            curva_broker([], IDX, deposito=0.0)


class TestResumen:
    def test_retorno_y_caida_salen_de_la_curva(self):
        cierres = [Cierre(IDX[2], 200.0), Cierre(IDX[5], -100.0),
                   Cierre(IDX[8], 50.0)]
        r = resumen_broker(cierres, IDX, "4h", deposito=1000.0)
        assert r.total_return == pytest.approx(0.15)
        # De 1,20 a 1,10: una caída del 8,33%.
        assert r.max_drawdown == pytest.approx(-100 / 1200, rel=1e-6)
        assert r.n_trades == 3

    def test_la_caida_es_de_BALANCE_y_por_eso_se_queda_corta(self):
        """Solo se conoce el resultado REALIZADO, así que la curva es escalonada.

        Una posición que se hundió y recuperó antes de cerrar no deja rastro. La
        caída de balance es por construcción menor o igual que la de equity, y
        eso hay que decirlo al citarla, no descubrirlo después.
        """
        r = resumen_broker([Cierre(IDX[4], 10.0)], IDX, "4h", deposito=1000.0)
        assert r.max_drawdown == 0.0

    def test_win_rate_y_profit_factor_por_operacion(self):
        cierres = [Cierre(IDX[1], 30.0), Cierre(IDX[3], -10.0),
                   Cierre(IDX[5], 20.0), Cierre(IDX[7], -20.0)]
        r = resumen_broker(cierres, IDX, "4h", deposito=1000.0)
        assert r.win_rate == pytest.approx(0.5)
        assert r.profit_factor == pytest.approx(50 / 30)
        assert r.expectancy == pytest.approx(20 / 4 / 1000 * 100)

    def test_sin_operaciones_no_inventa_metricas(self):
        r = resumen_broker([], IDX, "4h", deposito=1000.0)
        assert r.n_trades == 0
        assert r.total_return == 0.0


class TestDescomposicion:
    """La pregunta que motivó separar las columnas: ¿señal o financiación?"""

    def test_separa_las_tres_fuentes(self):
        cierres = [Cierre(IDX[2], beneficio=100.0, swap=400.0, comision=-10.0),
                   Cierre(IDX[5], beneficio=-50.0, swap=200.0, comision=-10.0)]
        d = descomposicion(cierres, deposito=1000.0)
        assert d["beneficio"] == pytest.approx(0.05)
        assert d["swap"] == pytest.approx(0.60)
        assert d["comision"] == pytest.approx(-0.02)
        assert d["total"] == pytest.approx(0.63)

    def test_el_resultado_de_un_cierre_es_la_suma(self):
        c = Cierre(IDX[0], beneficio=10.0, swap=3.0, comision=-1.0)
        assert c.resultado == pytest.approx(12.0)

    def test_sin_swap_ni_comision_el_resultado_es_el_beneficio(self):
        """Los símbolos sembrados se crean con swap cero: la etapa 1 cae aquí."""
        c = Cierre(IDX[0], beneficio=7.0)
        assert c.resultado == pytest.approx(7.0)


class TestElBeneficioSeComprueba:
    """Un beneficio que no cuadra con el precio NO puede llegar a un gráfico."""

    def _tabla(self, beneficios):
        return pd.DataFrame({
            "simbolo": ["A"] * len(beneficios),
            "direccion": ["largo"] * len(beneficios),
            "precio_entrada": [100.0] * len(beneficios),
            "precio_salida": [101.0] * len(beneficios),
            "lotes": [1.0] * len(beneficios),
            "beneficio": beneficios,
            "swap": [0.0] * len(beneficios),
            "comision": [0.0] * len(beneficios),
            "barra_ejecucion_salida": [str(IDX[1])] * len(beneficios),
        })

    def test_pasa_cuando_concuerda(self):
        # 1 lote x 1000 por unidad x 100 x 1% = 1000 de beneficio esperado.
        t = self._tabla([1000.0, 1000.0, 1000.0, 1000.0])
        assert len(cierres_desde_csv(t, {"A": 1000.0})) == 4

    def test_se_apaga_cuando_la_mayoria_no_cuadra(self):
        """Es el caso real: el 83% salía a cero o con el signo cambiado."""
        t = self._tabla([1000.0, 0.0, -5000.0, 0.0])
        assert cierres_desde_csv(t, {"A": 1000.0}) == []

    def test_aguanta_la_deriva_del_tipo_de_cambio(self):
        """El nocional se calcula con el cambio de HOY: un factor ~1,4 en los
        cruces de yen es esperable y no debe apagar el dato."""
        t = self._tabla([1400.0, 1390.0, 1380.0, 1410.0])
        assert len(cierres_desde_csv(t, {"A": 1000.0})) == 4

    def test_sin_referencia_no_comprueba_y_lo_dice_el_nombre(self):
        t = self._tabla([1000.0, 0.0, -5000.0, 0.0])
        assert len(cierres_desde_csv(t)) == 4


class TestElCsvDeUnInstrumento:
    """No lleva columna `simbolo`: toda la corrida es el mismo instrumento.

    La comprobación la daba por supuesta y reventaba con KeyError, dejando 66
    de las 74 estrategias con una entrada de error en el archivo de resultados.
    """

    def _tabla(self, beneficios):
        return pd.DataFrame({
            "direccion": ["largo"] * len(beneficios),
            "precio_entrada": [100.0] * len(beneficios),
            "precio_salida": [101.0] * len(beneficios),
            "lotes": [1.0] * len(beneficios),
            "beneficio": beneficios,
            "swap": [0.0] * len(beneficios),
            "comision": [0.0] * len(beneficios),
            "barra_ejecucion_salida": [str(IDX[1])] * len(beneficios),
        })

    def test_comprueba_sin_columna_simbolo(self):
        t = self._tabla([1000.0, 1000.0, 1000.0, 1000.0])
        assert len(cierres_desde_csv(t, {"USDJPY": 1000.0})) == 4

    def test_y_sigue_apagandose_si_no_cuadra(self):
        t = self._tabla([1000.0, 0.0, -5000.0, 0.0])
        assert cierres_desde_csv(t, {"USDJPY": 1000.0}) == []

    def test_varios_simbolos_sin_columna_no_se_da_por_bueno(self):
        """Sin saber qué fila es de qué símbolo no se puede comprobar, y
        afirmar que cuadra sería peor que no comprobar."""
        t = self._tabla([1000.0, 1000.0])
        assert cierres_desde_csv(t, {"A": 1000.0, "B": 500.0}) == []
