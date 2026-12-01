"""La conciliación entre las operaciones de Python y las de MT5.

Es el único juez del port, así que sus modos de fallo importan más que los de
cualquier otro módulo: si empareja mal, un port defectuoso se declara fiel.
"""

from __future__ import annotations

import pandas as pd
import pytest

from team_agent.mt5.conciliar import (
    Operacion,
    conciliar,
    Diagnostico,
)


# Índice de barras de 4h, sin huecos, para los casos base.
INDICE = pd.date_range("2020-01-01", periods=40, freq="4h")


def _op(
    n: int,
    i_entrada: int,
    i_salida: int,
    direccion: str = "largo",
    indice: pd.DatetimeIndex = INDICE,
) -> Operacion:
    """Operación cuya señal de entrada es la barra `i_entrada` del índice.

    La ejecución va en la siguiente, que es la regla del motor.
    """
    return Operacion(
        n=n,
        direccion=direccion,
        barra_senal_entrada=indice[i_entrada],
        barra_ejecucion_entrada=indice[i_entrada + 1],
        precio_entrada=100.0 + i_entrada,
        barra_senal_salida=indice[i_salida],
        barra_ejecucion_salida=indice[i_salida + 1],
        precio_salida=100.0 + i_salida,
        tamano=1.0,
    )


class TestEmparejamiento:
    def test_listas_identicas_emparejan_todo(self):
        ops = [_op(1, 5, 8), _op(2, 12, 15)]
        r = conciliar(ops, list(ops), INDICE)

        assert r.pct_emparejadas == 1.0
        assert r.pct_salida_coincide == 1.0
        assert not r.huerfanas_python
        assert not r.huerfanas_mt5
        assert r.pasa_la_puerta

    def test_empareja_por_barra_de_senal_no_por_numero(self):
        """El orden y la numeración de MT5 no tienen por qué coincidir."""
        python = [_op(1, 5, 8), _op(2, 12, 15)]
        mt5 = [_op(77, 12, 15), _op(99, 5, 8)]

        r = conciliar(python, mt5, INDICE)

        assert r.pct_emparejadas == 1.0
        # Cada par apunta a la misma barra de señal aunque los `n` difieran.
        for op_py, op_mt5 in r.emparejadas:
            assert op_py.barra_senal_entrada == op_mt5.barra_senal_entrada

    def test_operacion_solo_en_python_es_huerfana(self):
        python = [_op(1, 5, 8), _op(2, 12, 15)]
        mt5 = [_op(1, 5, 8)]

        r = conciliar(python, mt5, INDICE)

        assert r.pct_emparejadas == 0.5
        assert [o.barra_senal_entrada for o in r.huerfanas_python] == [INDICE[12]]
        assert not r.huerfanas_mt5
        assert not r.pasa_la_puerta

    def test_operacion_solo_en_mt5_es_huerfana(self):
        """Una operación de más es tan grave como una de menos."""
        python = [_op(1, 5, 8)]
        mt5 = [_op(1, 5, 8), _op(2, 20, 25)]

        r = conciliar(python, mt5, INDICE)

        assert r.pct_emparejadas == 1.0  # todas las de Python encontraron par
        assert [o.barra_senal_entrada for o in r.huerfanas_mt5] == [INDICE[20]]
        # …y aun así no pasa: hay una operación inventada.
        assert not r.pasa_la_puerta

    def test_entradas_coinciden_pero_salidas_no(self):
        python = [_op(1, 5, 8)]
        mt5 = [_op(1, 5, 9)]

        r = conciliar(python, mt5, INDICE)

        assert r.pct_emparejadas == 1.0
        assert r.pct_salida_coincide == 0.0
        assert not r.pasa_la_puerta

    def test_direccion_distinta_no_empareja(self):
        """Misma barra pero signo opuesto no es la misma operación."""
        python = [_op(1, 5, 8, "largo")]
        mt5 = [_op(1, 5, 8, "corto")]

        r = conciliar(python, mt5, INDICE)

        assert r.pct_emparejadas == 0.0
        assert r.huerfanas_python and r.huerfanas_mt5

    def test_sin_operaciones_en_python_no_divide_por_cero(self):
        r = conciliar([], [], INDICE)
        assert r.pct_emparejadas == 0.0
        assert not r.pasa_la_puerta


class TestPuerta:
    """≥99% emparejadas y, de esas, ≥99% con la misma barra de salida."""

    LARGO = pd.date_range("2020-01-01", periods=500, freq="4h")

    def _lote(self, n: int):
        return [_op(i, i * 2, i * 2 + 1, indice=self.LARGO) for i in range(n)]

    def test_una_de_doscientas_falla_y_pasa(self):
        python = self._lote(200)
        mt5 = list(python[:-1])  # 199/200 = 0,995

        r = conciliar(python, mt5, self.LARGO)

        assert r.pct_emparejadas >= 0.99
        assert r.pasa_la_puerta

    def test_una_de_cincuenta_falla_y_no_pasa(self):
        """Con pocas operaciones el 1% no alcanza para perder ninguna."""
        python = self._lote(50)
        mt5 = list(python[:-1])  # 49/50 = 0,98

        r = conciliar(python, mt5, self.LARGO)

        assert r.pct_emparejadas < 0.99
        assert not r.pasa_la_puerta


class TestDiagnostico:
    """La clasificación es lo que hace dirigido al bucle de iteración."""

    def test_desfase_constante_de_una_barra(self):
        """El error clásico de MQL5: `[0]` es la barra que se está formando."""
        python = [_op(1, 5, 8), _op(2, 12, 15), _op(3, 20, 24)]
        mt5 = [_op(1, 6, 9), _op(2, 13, 16), _op(3, 21, 25)]

        r = conciliar(python, mt5, INDICE)

        assert r.pct_emparejadas == 0.0
        assert r.diagnostico is Diagnostico.DESFASE_CONSTANTE

    def test_faltan_las_primeras_y_el_resto_coincide(self):
        """Warm-up distinto: `min_periods` de pandas frente al buffer del port."""
        python = [_op(1, 2, 3), _op(2, 5, 8), _op(3, 12, 15), _op(4, 20, 24)]
        mt5 = python[2:]

        r = conciliar(python, mt5, INDICE)

        assert r.diagnostico is Diagnostico.WARM_UP

    def test_nada_coincide_desde_una_fecha(self):
        """Hueco en la siembra o desalineación de límites de barra."""
        python = [_op(1, 2, 3), _op(2, 5, 8), _op(3, 12, 15), _op(4, 20, 24)]
        mt5 = python[:2]

        r = conciliar(python, mt5, INDICE)

        assert r.diagnostico is Diagnostico.CORTE_AL_FINAL

    def test_entradas_bien_salidas_mal_apunta_a_la_salida(self):
        python = [_op(1, 2, 3), _op(2, 5, 8), _op(3, 12, 15)]
        mt5 = [_op(1, 2, 4), _op(2, 5, 9), _op(3, 12, 16)]

        r = conciliar(python, mt5, INDICE)

        assert r.diagnostico is Diagnostico.SALIDA

    def test_una_suelta_en_el_medio_es_aislada(self):
        python = [_op(1, 2, 3), _op(2, 5, 8), _op(3, 12, 15), _op(4, 20, 24)]
        mt5 = [python[0], python[1], python[3]]

        r = conciliar(python, mt5, INDICE)

        assert r.diagnostico is Diagnostico.AISLADA

    def test_todo_coincide_no_hay_diagnostico(self):
        ops = [_op(1, 5, 8), _op(2, 12, 15)]
        r = conciliar(ops, list(ops), INDICE)
        assert r.diagnostico is None


class TestNormalizacionDeTimestamps:
    """La trampa de decisions/0059: los dos lados estampan cosas distintas.

    En Python el timestamp de la operación es la barra que GENERÓ la señal; en
    MT5 es la barra en la que se EJECUTÓ. Si el constructor desde MT5 no
    retrocede una barra, el 100% de las operaciones aparece desfasado y parece
    un fallo del port.
    """

    def test_desde_ejecucion_retrocede_a_la_barra_de_senal(self):
        op = Operacion.desde_ejecucion(
            n=1,
            direccion="largo",
            barra_ejecucion_entrada=INDICE[6],
            precio_entrada=106.0,
            barra_ejecucion_salida=INDICE[9],
            precio_salida=109.0,
            tamano=1.0,
            indice=INDICE,
        )

        assert op.barra_senal_entrada == INDICE[5]
        assert op.barra_senal_salida == INDICE[8]

    def test_asi_construida_empareja_con_la_de_python(self):
        python = [_op(1, 5, 8)]
        mt5 = [
            Operacion.desde_ejecucion(
                n=1,
                direccion="largo",
                barra_ejecucion_entrada=INDICE[6],
                precio_entrada=105.0,
                barra_ejecucion_salida=INDICE[9],
                precio_salida=108.0,
                tamano=1.0,
                indice=INDICE,
            )
        ]

        assert conciliar(python, mt5, INDICE).pct_emparejadas == 1.0

    def test_ejecucion_en_la_primera_barra_no_tiene_senal_previa(self):
        """No se puede retroceder desde la barra 0: es un dato corrupto."""
        with pytest.raises(ValueError, match="anterior"):
            Operacion.desde_ejecucion(
                n=1,
                direccion="largo",
                barra_ejecucion_entrada=INDICE[0],
                precio_entrada=100.0,
                barra_ejecucion_salida=INDICE[3],
                precio_salida=103.0,
                tamano=1.0,
                indice=INDICE,
            )

    def test_barra_fuera_del_indice_es_error(self):
        """Si MT5 operó en una barra que el índice no tiene, la siembra falló."""
        with pytest.raises(ValueError, match="índice"):
            Operacion.desde_ejecucion(
                n=1,
                direccion="largo",
                barra_ejecucion_entrada=pd.Timestamp("2019-06-01 02:00"),
                precio_entrada=100.0,
                barra_ejecucion_salida=INDICE[3],
                precio_salida=103.0,
                tamano=1.0,
                indice=INDICE,
            )


class TestIndiceConHuecos:
    """El remuestreo hace `dropna()`, así que el índice real tiene huecos.

    Retroceder "una barra" significa la anterior DEL ÍNDICE, no una resta de
    cuatro horas: los fines de semana romperían la aritmética.
    """

    def test_retrocede_por_posicion_y_no_por_reloj(self):
        indice = pd.DatetimeIndex(
            [
                pd.Timestamp("2020-01-03 20:00"),  # viernes
                pd.Timestamp("2020-01-06 00:00"),  # lunes: hueco de 52 h
                pd.Timestamp("2020-01-06 04:00"),
            ]
        )

        op = Operacion.desde_ejecucion(
            n=1,
            direccion="largo",
            barra_ejecucion_entrada=indice[1],
            precio_entrada=100.0,
            barra_ejecucion_salida=indice[2],
            precio_salida=101.0,
            tamano=1.0,
            indice=indice,
        )

        assert op.barra_senal_entrada == indice[0]
