"""Emparejamiento de aperturas de par.

Una operación de par son dos apuntes abiertos a la vez, y la puerta se mide
sobre APERTURAS, no sobre apuntes (decisions/0098). La dirección entra en la
clave a propósito: un port que invirtiera las dos patas —comprando B y
vendiendo A— pasaría al 100% si solo se compararan las barras.
"""

from __future__ import annotations

import pandas as pd
import pytest

from team_agent.mt5.conciliar_par import Apertura, Pata, conciliar_par

INDICE = pd.date_range("2020-01-01", periods=60, freq="4h", name="timestamp")


def _ap(n: int, i_ent: int, i_sal: int, dir_a: str = "largo") -> Apertura:
    """Apertura con las dos patas opuestas; A marca la dirección del spread."""
    dir_b = "corto" if dir_a == "largo" else "largo"
    return Apertura(
        n=n,
        pata_a=Pata("audjpy", dir_a, 87.0 + i_ent, 87.0 + i_sal, 0.5),
        pata_b=Pata("gbpjpy", dir_b, 150.0 + i_ent, 150.0 + i_sal, 0.5),
        barra_senal_entrada=INDICE[i_ent],
        barra_ejecucion_entrada=INDICE[i_ent + 1],
        barra_senal_salida=INDICE[i_sal],
        barra_ejecucion_salida=INDICE[i_sal + 1],
    )


def _misma_direccion(n: int = 0, i_ent: int = 5, i_sal: int = 9) -> Apertura:
    """Las dos patas al mismo lado: no es un spread, es doble apuesta."""
    return Apertura(
        n=n,
        pata_a=Pata("audjpy", "largo", 87.0, 88.0, 0.5),
        pata_b=Pata("gbpjpy", "largo", 150.0, 151.0, 0.5),
        barra_senal_entrada=INDICE[i_ent],
        barra_ejecucion_entrada=INDICE[i_ent + 1],
        barra_senal_salida=INDICE[i_sal],
        barra_ejecucion_salida=INDICE[i_sal + 1],
    )


class TestDireccionDelSpread:
    def test_la_marca_la_pata_a(self):
        assert _ap(0, 5, 9, "largo").direccion_spread == "largo"
        assert _ap(0, 5, 9, "corto").direccion_spread == "corto"

    def test_las_patas_tienen_que_ser_opuestas(self):
        assert _ap(0, 5, 9).patas_opuestas

    def test_dos_patas_en_la_misma_direccion_es_malformada(self):
        assert not _misma_direccion().patas_opuestas


class TestEmparejamiento:
    def test_identicas_emparejan(self):
        ops = [_ap(0, 5, 9), _ap(1, 20, 24, "corto")]
        r = conciliar_par(ops, list(ops), INDICE)
        assert r.pct_emparejadas == 1.0
        assert r.pct_salida_coincide == 1.0
        assert r.pasa_la_puerta

    def test_empareja_por_barra_y_direccion_no_por_numero(self):
        python = [_ap(0, 5, 9), _ap(1, 20, 24, "corto")]
        mt5 = [_ap(77, 20, 24, "corto"), _ap(99, 5, 9)]
        r = conciliar_par(python, mt5, INDICE)
        assert r.pct_emparejadas == 1.0
        for a, b in r.emparejadas:
            assert a.clave == b.clave

    def test_invertir_las_dos_patas_no_empareja(self):
        """Comprar B y vender A es otra estrategia, no la misma."""
        r = conciliar_par([_ap(0, 5, 9, "largo")], [_ap(0, 5, 9, "corto")], INDICE)
        assert r.pct_emparejadas == 0.0
        assert not r.pasa_la_puerta

    def test_una_malformada_no_pasa_aunque_empareje(self):
        mala = _misma_direccion()
        r = conciliar_par([_ap(0, 5, 9)], [mala], INDICE)
        assert mala in r.malformadas
        assert not r.pasa_la_puerta

    def test_salida_distinta_cuenta(self):
        r = conciliar_par([_ap(0, 5, 9)], [_ap(0, 5, 11)], INDICE)
        assert r.pct_emparejadas == 1.0
        assert r.pct_salida_coincide == 0.0
        assert not r.pasa_la_puerta

    def test_huerfana_de_mt5_impide_pasar(self):
        r = conciliar_par([_ap(0, 5, 9)], [_ap(0, 5, 9), _ap(1, 20, 24)], INDICE)
        assert r.pct_emparejadas == 1.0
        assert len(r.huerfanas_mt5) == 1
        assert not r.pasa_la_puerta

    def test_huerfana_de_python_baja_el_porcentaje(self):
        r = conciliar_par([_ap(0, 5, 9), _ap(1, 20, 24)], [_ap(0, 5, 9)], INDICE)
        assert r.pct_emparejadas == 0.5
        assert len(r.huerfanas_python) == 1
        assert not r.pasa_la_puerta

    def test_sin_aperturas_no_pasa(self):
        r = conciliar_par([], [], INDICE)
        assert not r.pasa_la_puerta


class TestPuerta:
    """≥99% de aperturas y, de esas, ≥99% con la misma barra de salida."""

    def _lote(self, n: int):
        largo = pd.date_range("2020-01-01", periods=n * 3 + 10, freq="4h")
        return [
            Apertura(
                n=i,
                pata_a=Pata("audjpy", "largo", 87.0, 88.0, 0.5),
                pata_b=Pata("gbpjpy", "corto", 150.0, 151.0, 0.5),
                barra_senal_entrada=largo[i * 2],
                barra_ejecucion_entrada=largo[i * 2 + 1],
                barra_senal_salida=largo[i * 2 + 1],
                barra_ejecucion_salida=largo[i * 2 + 2],
            )
            for i in range(n)
        ], largo

    def test_una_de_doscientas_falla_y_pasa(self):
        ops, idx = self._lote(200)
        r = conciliar_par(ops, list(ops[:-1]), idx)
        assert r.pct_emparejadas >= 0.99
        assert r.pasa_la_puerta

    def test_una_de_cincuenta_falla_y_no_pasa(self):
        ops, idx = self._lote(50)
        r = conciliar_par(ops, list(ops[:-1]), idx)
        assert r.pct_emparejadas < 0.99
        assert not r.pasa_la_puerta


class TestDesdeVectorbt:
    """La forma real de `records_readable`: una fila por pata, `Column` A/B."""

    def _filas(self, dir_a="Long", dir_b="Short"):
        return pd.DataFrame([
            {"Column": "A", "Entry Timestamp": INDICE[5], "Exit Timestamp": INDICE[9],
             "Avg Entry Price": 87.9, "Avg Exit Price": 87.5, "Size": 0.56,
             "Direction": dir_a, "Exit Trade Id": 0},
            {"Column": "B", "Entry Timestamp": INDICE[5], "Exit Timestamp": INDICE[9],
             "Avg Entry Price": 150.2, "Avg Exit Price": 150.8, "Size": 0.33,
             "Direction": dir_b, "Exit Trade Id": 0},
        ])

    def test_agrupa_las_dos_patas(self):
        ap = Apertura.desde_vectorbt(self._filas(), INDICE)
        assert ap.direccion_spread == "largo"
        assert ap.patas_opuestas
        assert ap.pata_a.precio_entrada == pytest.approx(87.9)
        assert ap.pata_b.precio_entrada == pytest.approx(150.2)

    def test_la_barra_de_ejecucion_es_la_siguiente_a_la_de_senal(self):
        """VectorBT estampa la barra que GENERÓ la señal (engine.py lo advierte)."""
        ap = Apertura.desde_vectorbt(self._filas(), INDICE)
        assert ap.barra_senal_entrada == INDICE[5]
        assert ap.barra_ejecucion_entrada == INDICE[6]
        assert ap.barra_senal_salida == INDICE[9]
        assert ap.barra_ejecucion_salida == INDICE[10]

    def test_el_signo_de_la_pata_a_manda(self):
        ap = Apertura.desde_vectorbt(self._filas("Short", "Long"), INDICE)
        assert ap.direccion_spread == "corto"
        assert ap.patas_opuestas


class TestDesdeEjecucion:
    """El espejo de `desde_vectorbt`, leyendo el CSV del arnés de MQL5."""

    IDX = pd.date_range("2020-01-01", periods=12, freq="4h", name="timestamp")

    def _filas(self, **cambios):
        base = {
            "apertura": 3,
            "barra_ejecucion_entrada": self.IDX[4],
            "barra_ejecucion_salida": self.IDX[8],
        }
        base.update(cambios)
        return pd.DataFrame([
            {"simbolo": "AUD", "direccion": "largo", "precio_entrada": 80.0,
             "precio_salida": 82.0, "tamano": 0.75, "aviso": "", **base},
            {"simbolo": "GBP", "direccion": "corto", "precio_entrada": 140.0,
             "precio_salida": 139.0, "tamano": 0.50, "aviso": "", **base},
        ])

    def test_retrocede_a_la_barra_de_senal(self):
        """MT5 estampa la EJECUCIÓN; Python empareja por la señal, una antes."""
        ap = Apertura.desde_ejecucion(self._filas(), self.IDX, "AUD", "GBP")
        assert ap.barra_ejecucion_entrada == self.IDX[4]
        assert ap.barra_senal_entrada == self.IDX[3]
        assert ap.barra_senal_salida == self.IDX[7]

    def test_identifica_las_patas_por_simbolo_no_por_orden(self):
        filas = self._filas().iloc[::-1].reset_index(drop=True)
        ap = Apertura.desde_ejecucion(filas, self.IDX, "AUD", "GBP")
        assert ap.pata_a.symbol == "A"
        assert ap.pata_a.direccion == "largo"
        assert ap.direccion_spread == "largo"

    def test_una_pata_que_falta_no_se_construye_a_medias(self):
        filas = self._filas().iloc[[0]]
        with pytest.raises(ValueError, match="GBP"):
            Apertura.desde_ejecucion(filas, self.IDX, "AUD", "GBP")

    def test_el_precio_cero_de_la_pata_huerfana_no_es_un_precio(self):
        """El arnés escribe 0 en la pata que no abrió. Tomarlo por precio daría
        un resultado enorme y falso."""
        filas = self._filas()
        filas.loc[1, "precio_salida"] = 0.0
        filas.loc[:, "aviso"] = "la segunda pata no abrio: apertura abortada"
        ap = Apertura.desde_ejecucion(filas, self.IDX, "AUD", "GBP")
        assert ap.pata_b.precio_salida is None
        assert ap.barra_ejecucion_salida is None
        assert ap.aviso

    def test_empareja_contra_la_de_vectorbt(self):
        """La prueba que importa: los dos constructores dan la misma clave."""
        py = Apertura(
            n=3,
            pata_a=Pata("A", "largo", 80.0, 82.0, 0.75),
            pata_b=Pata("B", "corto", 140.0, 139.0, 0.50),
            barra_senal_entrada=self.IDX[3],
            barra_ejecucion_entrada=self.IDX[4],
            barra_senal_salida=self.IDX[7],
            barra_ejecucion_salida=self.IDX[8],
        )
        mt = Apertura.desde_ejecucion(self._filas(), self.IDX, "AUD", "GBP")
        assert py.clave == mt.clave
        res = conciliar_par([py], [mt], self.IDX)
        assert res.pct_emparejadas == 1.0
        assert res.pct_salida_coincide == 1.0
