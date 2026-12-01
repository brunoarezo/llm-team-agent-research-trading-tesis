"""Consultas agregadas del experimento entero.

Estas viven en un módulo y no en el cuaderno para poder probarlas: un `.ipynb`
con SQL incrustado no se testea y se copia mal entre análisis.
"""

from __future__ import annotations

import pandas as pd
import pytest

from team_agent.analysis import panorama as pan


def fila(**kw) -> dict:
    base = dict(id="x", team="kimi", session_num=1, name="idea", symbol="xauusd",
                timeframe="1h", status="VETOED", n_trades_is=0, n_trades_oos=0,
                veto_reason=None, created_at="2026-08-26T00:00:00Z",
                code_file="c.py", best_params=None, deflated_sharpe=None,
                sharpe_oos=None, sharpe_referencia=None)
    return {**base, **kw}


def marco(*filas) -> pd.DataFrame:
    df = pd.DataFrame(list(filas))
    df["aprobada"] = df["status"] == "ACTIVE"
    df["etapa"] = df.apply(pan._etapa_de_caida, axis=1)
    df["familia_rechazo"] = df["veto_reason"].map(pan.familia_de)
    return df


class TestEtapaDeCaida:
    def test_aprobada(self):
        assert pan._etapa_de_caida(fila(status="ACTIVE")) == "aprobada"

    def test_llego_a_los_gates_si_tiene_informe(self):
        assert pan._etapa_de_caida(fila(deflated_sharpe=0.4)) == "gates"

    def test_llego_a_los_gates_si_tiene_operaciones(self):
        assert pan._etapa_de_caida(fila(n_trades_oos=120)) == "gates"

    def test_cayo_en_el_optimizer_si_tiene_parametros(self):
        assert pan._etapa_de_caida(fila(best_params='{"p": 3}')) == "optimizer"

    def test_cayo_en_el_optimizer_por_su_motivo(self):
        assert pan._etapa_de_caida(
            fila(veto_reason="el óptimo cae en el borde del rango")) == "optimizer"

    def test_cayo_en_el_coder(self):
        assert pan._etapa_de_caida(
            fila(veto_reason="falta la función obligatoria 'indicators'")) == "coder"

    def test_un_nulo_de_pandas_no_cuenta_como_optimizado(self):
        """`if nan:` es VERDADERO.

        Comprobarlo así daba por optimizada toda estrategia que ni siquiera
        había compilado, y el embudo decía que las 37 superaban el Coder cuando
        diez habían muerto ahí (decisions/0040).
        """
        import numpy as np
        assert pan._etapa_de_caida(
            fila(best_params=np.nan, veto_reason="falta la función")) == "coder"

    def test_el_espacio_vacio_serializado_tampoco(self):
        """`param_space` se guarda como '{}' cuando no hay, y '{}' es truthy."""
        assert pan._etapa_de_caida(
            fila(best_params="{}", veto_reason="falta la función")) == "coder"


class TestFamiliaDeRechazo:
    @pytest.mark.parametrize("motivo,esperada", [
        ("el óptimo cae en el borde del rango explorado", "borde del rango"),
        ("entorno frágil: solo 8 de 10 vecinos", "entorno frágil"),
        ("el Sharpe no sobrevive al sesgo de selección: DSR 0.41 tras 25 ensayos",
         "sesgo de selección (DSR)"),
        ("usa datos futuros en ['atr']", "usa datos futuros"),
        ("la señal no dispara nunca", "señal que no dispara"),
        ("un motivo que nadie previó", "otros"),
    ])
    def test_agrupa_por_familia(self, motivo, esperada):
        assert pan.familia_de(motivo) == esperada

    def test_las_cifras_concretas_no_crean_familias_nuevas(self):
        """Sin agrupar, cada veto sería su propia categoría y no habría patrón."""
        a = pan.familia_de("sesgo de selección: DSR 0.41 tras 25 ensayos")
        b = pan.familia_de("sesgo de selección: DSR 0.73 tras 25 ensayos")
        assert a == b

    def test_el_veto_de_costes_del_ajuste_no_cuenta_como_el_de_evaluacion(self):
        """Los dos textos comparten "no sobrevive al doble de costes": sin una
        familia propia, comprobada ANTES, el veto del tramo de ajuste
        (decisions/0143) inflaría la cuenta del gate 2, que es otro tramo y
        otro momento del embudo."""
        ajuste = pan.familia_de(
            "el edge no sobrevive al doble de costes en el tramo de ajuste "
            "(Sharpe -0.20 con costes x2, y los costes se llevan el 83% del "
            "beneficio bruto por operación)")
        evaluacion = pan.familia_de(
            "el edge no sobrevive al doble de costes (Sharpe 0.12)")
        assert ajuste == "costes en el ajuste"
        assert evaluacion == "no sobrevive a los costes"

    def test_sin_motivo(self):
        import numpy as np
        assert pan.familia_de(None) == "sin motivo"
        assert pan.familia_de(np.nan) == "sin motivo"
        assert pan.familia_de("   ") == "sin motivo"


class TestEmbudo:
    def test_cuenta_los_supervivientes_de_cada_etapa(self):
        df = marco(
            fila(veto_reason="falta la función"),
            fila(veto_reason="falta la función"),
            fila(veto_reason="el óptimo cae en el borde"),
            fila(deflated_sharpe=0.2),
            fila(status="ACTIVE", deflated_sharpe=0.9),
        )
        e = pan.embudo(df)
        assert e["Ideas con código pedido"] == 5
        assert e["Superan el Coder"] == 3
        assert e["Superan el Optimizer"] == 2
        assert e["Aprobadas"] == 1

    def test_es_acumulativo_hacia_abajo(self):
        """Cada peldaño incluye a los siguientes: nunca sube."""
        df = marco(fila(veto_reason="falta la función"), fila(status="ACTIVE"))
        vals = list(pan.embudo(df))
        assert vals == sorted(vals, reverse=True)


class TestMejores:
    def test_ordena_por_el_tramo_que_no_vio(self):
        """Ordenar por dentro de muestra premiaría el sobreajuste."""
        df = marco(
            fila(id="a", status="ACTIVE", sharpe_oos=0.5),
            fila(id="b", status="ACTIVE", sharpe_oos=1.9),
            fila(id="c", status="ACTIVE", sharpe_oos=1.2),
        )
        assert list(pan.mejores(df, 3)["id"]) == ["b", "c", "a"]

    def test_por_defecto_solo_aprobadas(self):
        df = marco(fila(id="a", status="ACTIVE", sharpe_oos=0.5),
                   fila(id="b", sharpe_oos=9.9, deflated_sharpe=0.1))
        assert list(pan.mejores(df)["id"]) == ["a"]

    def test_puede_incluir_las_vetadas_que_llegaron_a_backtest(self):
        df = marco(fila(id="a", status="ACTIVE", sharpe_oos=0.5),
                   fila(id="b", sharpe_oos=9.9, deflated_sharpe=0.1),
                   fila(id="c", veto_reason="falta la función"))
        ids = list(pan.mejores(df, solo_aprobadas=False)["id"])
        assert ids == ["b", "a"], "las que no llegaron a backtest no tienen curva"

    def test_respeta_el_tope(self):
        df = marco(*[fila(id=str(i), status="ACTIVE", sharpe_oos=i) for i in range(10)])
        assert len(pan.mejores(df, 3)) == 3


class TestConteoVigenteDeAprobadas:
    """`sessions.n_approved` se queda atrás del re-juicio (decisions/0075).

    Lo que la sesión reportó cuando corrió y lo que está aprobado hoy son dos
    cosas distintas en cuanto una estrategia se vuelve a juzgar. La columna es
    el registro histórico; el conteo vigente se deriva de `strategies`.
    """

    def _base(self, tmp_path, sesiones, estrategias):
        import sqlite3
        d = tmp_path / "exp"
        d.mkdir()
        c = sqlite3.connect(d / "experiment.db")
        c.execute("CREATE TABLE sessions (team TEXT, session_num INT,"
                  " n_approved INT)")
        c.execute("CREATE TABLE strategies (team TEXT, session_num INT,"
                  " status TEXT)")
        c.executemany("INSERT INTO sessions VALUES (?,?,?)", sesiones)
        c.executemany("INSERT INTO strategies VALUES (?,?,?)", estrategias)
        c.commit()
        c.close()
        return d

    def test_cuenta_desde_strategies_y_no_desde_la_columna(self, tmp_path):
        d = self._base(
            tmp_path,
            sesiones=[("kimi", 1, 0)],          # la sesión reportó cero…
            estrategias=[("kimi", 1, "ACTIVE"),  # …y el re-juicio aprobó dos
                         ("kimi", 1, "ACTIVE"),
                         ("kimi", 1, "VETOED")])
        df = pan.sesiones(d)
        assert df.loc[0, "aprobadas_vigentes"] == 2
        assert df.loc[0, "n_approved"] == 0, "la columna histórica no se toca"

    def test_una_aprobada_que_luego_se_veto_deja_de_contar(self, tmp_path):
        d = self._base(tmp_path,
                       sesiones=[("claude", 3, 1)],
                       estrategias=[("claude", 3, "VETOED")])
        df = pan.sesiones(d)
        assert df.loc[0, "aprobadas_vigentes"] == 0
        assert df.loc[0, "n_approved"] == 1

    def test_una_sesion_sin_estrategias_cuenta_cero_y_no_NaN(self, tmp_path):
        d = self._base(tmp_path, sesiones=[("kimi", 9, None)], estrategias=[])
        df = pan.sesiones(d)
        assert df.loc[0, "aprobadas_vigentes"] == 0
        assert df["aprobadas_vigentes"].dtype.kind == "i"
