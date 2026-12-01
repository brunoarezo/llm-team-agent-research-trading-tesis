"""Las métricas se recalculan a partir de la lista de operaciones.

No se leen del informe del Strategy Tester: su Sharpe usa otra convención de
anualización y otra definición de retorno, y mostraría una divergencia que no
existe (decisions/0059).

El test que importa es el de reproducción: las mismas operaciones que produce
`engine.py` tienen que dar las mismas nueve métricas. Si no, los números de MT5
no son comparables con los que ya están en `backtest_results`.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from team_agent.backtesting.engine import run_backtest
from team_agent.config.costs import cost_for
from team_agent.mt5.conciliar import Operacion
from team_agent.mt5.metricas import calcular, curva_equity

warnings.filterwarnings("ignore")

SYMBOL = "eurusd"
TIMEFRAME = "1h"


def _serie_con_forma(n: int = 400, semilla: int = 7) -> pd.DataFrame:
    """Precio con deriva y ruido: da operaciones ganadoras y perdedoras."""
    rng = np.random.default_rng(semilla)
    pasos = rng.normal(0.0002, 0.004, n)
    close = pd.Series(100 * np.exp(np.cumsum(pasos)))
    idx = pd.date_range("2020-01-01", periods=n, freq="1h")
    close.index = idx
    return pd.DataFrame(
        {
            "open": close.shift(1).bfill(),
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": 1.0,
        },
        index=idx,
    )


def _senales(ohlcv: pd.DataFrame, rapida: int = 5, lenta: int = 20):
    """Cruce de medias: no importa que sea buena, importa que opere."""
    r = ohlcv["close"].rolling(rapida).mean()
    l = ohlcv["close"].rolling(lenta).mean()
    dentro = (r > l).fillna(False)
    entradas = dentro & ~dentro.shift(1, fill_value=False)
    salidas = ~dentro & dentro.shift(1, fill_value=False)
    return entradas, salidas


def _operaciones_de(pf, indice) -> list[Operacion]:
    return [
        Operacion.desde_vectorbt(fila, indice)
        for _, fila in pf.trades.records_readable.iterrows()
    ]


@pytest.fixture(scope="module")
def caso():
    ohlcv = _serie_con_forma()
    entradas, salidas = _senales(ohlcv)
    resultado = run_backtest(ohlcv, entradas, salidas, SYMBOL, TIMEFRAME)
    ops = _operaciones_de(resultado.portfolio, ohlcv.index)
    return ohlcv, resultado, ops


class TestReproduceElMotor:
    """Nueve métricas, calculadas desde las operaciones, contra las del motor."""

    def test_hay_operaciones_suficientes_para_que_el_test_signifique_algo(self, caso):
        _, resultado, ops = caso
        assert resultado.n_trades >= 10
        assert len(ops) == resultado.n_trades

    @pytest.mark.parametrize(
        "campo",
        [
            "n_trades",
            "total_return",
            "max_drawdown",
            "sharpe_ratio",
            "sortino_ratio",
            "calmar_ratio",
            "win_rate",
            "profit_factor",
            "expectancy",
        ],
    )
    def test_metrica_coincide(self, caso, campo):
        ohlcv, resultado, ops = caso
        m = calcular(ops, ohlcv, TIMEFRAME, fees=cost_for(SYMBOL).fees)

        esperado = getattr(resultado, campo)
        obtenido = getattr(m, campo)

        if campo == "n_trades":
            assert obtenido == esperado
        elif campo in ("sharpe_ratio", "sortino_ratio"):
            # VectorBT usa otro `ddof` en la desviación; medido, la diferencia
            # es del orden de 1e-4. Más que eso es un cambio de definición.
            assert obtenido == pytest.approx(esperado, rel=1e-3)
        else:
            # Las otras siete reproducen a precisión de máquina.
            assert obtenido == pytest.approx(esperado, rel=1e-9, abs=1e-12)


class TestCurvaEquity:
    def test_empieza_en_el_capital_inicial_y_cubre_todas_las_barras(self, caso):
        ohlcv, _, ops = caso
        curva = curva_equity(ops, ohlcv, fees=cost_for(SYMBOL).fees)

        assert len(curva) == len(ohlcv)
        assert curva.index.equals(ohlcv.index)
        assert curva.iloc[0] == pytest.approx(1.0)

    def test_es_plana_mientras_no_hay_posicion(self, caso):
        ohlcv, _, ops = caso
        curva = curva_equity(ops, ohlcv, fees=cost_for(SYMBOL).fees)

        primera_entrada = min(o.barra_ejecucion_entrada for o in ops)
        antes = curva.loc[: primera_entrada - pd.Timedelta(TIMEFRAME)]
        assert antes.nunique() == 1

    def test_sin_operaciones_la_curva_es_plana(self):
        ohlcv = _serie_con_forma(50)
        curva = curva_equity([], ohlcv, fees=0.0001)
        assert (curva == 1.0).all()


class TestCostes:
    def test_mas_coste_reduce_el_retorno(self, caso):
        ohlcv, _, ops = caso
        barato = calcular(ops, ohlcv, TIMEFRAME, fees=0.00001)
        caro = calcular(ops, ohlcv, TIMEFRAME, fees=0.001)

        assert caro.total_return < barato.total_return

    def test_coste_cero_es_el_bruto(self, caso):
        """La etapa 2 no aplica bps: el tester ya cobró (decisions/0059)."""
        ohlcv, _, ops = caso
        sin = calcular(ops, ohlcv, TIMEFRAME, fees=0.0)
        con = calcular(ops, ohlcv, TIMEFRAME, fees=0.0005)
        assert sin.total_return > con.total_return


class TestCasosDegenerados:
    def test_sin_operaciones_las_metricas_no_revientan(self):
        ohlcv = _serie_con_forma(50)
        m = calcular([], ohlcv, TIMEFRAME, fees=0.0001)
        assert m.n_trades == 0
        assert m.total_return == 0.0
        assert np.isnan(m.sharpe_ratio)

    def test_sin_perdidas_el_profit_factor_es_infinito(self):
        """Un número grande mentiría: no hay pérdidas brutas con las que dividir."""
        ohlcv = _serie_con_forma(50)
        idx = ohlcv.index
        apertura = ohlcv["open"]
        # Un tramo que sube de verdad, buscado en vez de supuesto: fijar los
        # índices a mano dejaba el test saltado y sin cubrir nada.
        i, j = min(
            ((a, b) for a in range(1, 45) for b in range(a + 1, 49)),
            key=lambda p: apertura.iloc[p[0]] - apertura.iloc[p[1]],
        )
        assert apertura.iloc[j] > apertura.iloc[i]

        op = Operacion(
            n=0,
            direccion="largo",
            barra_senal_entrada=idx[i - 1],
            barra_ejecucion_entrada=idx[i],
            precio_entrada=float(apertura.iloc[i]),
            barra_senal_salida=idx[j - 1],
            barra_ejecucion_salida=idx[j],
            precio_salida=float(apertura.iloc[j]),
            tamano=1.0,
        )
        m = calcular([op], ohlcv, TIMEFRAME, fees=0.0)
        assert np.isinf(m.profit_factor)


class TestNormalizacionDeEscala:
    """MT5 no puede correr con depósito 100: el lote redondearía a cero.

    Corre con uno realista y aquí se reescala. Las razones son invariantes; el
    expectancy, que es absoluto, es el que lo necesita.
    """

    def test_las_razones_no_cambian(self, caso):
        from team_agent.mt5.metricas import CAPITAL_INICIAL, normalizar_al_capital_base

        ohlcv, _, ops = caso
        deposito = 100_000.0
        factor = deposito / CAPITAL_INICIAL
        a_escala = [
            Operacion(**{**o.__dict__, "tamano": o.tamano * factor}) for o in ops
        ]

        grande = calcular(a_escala, ohlcv, TIMEFRAME, fees=0.0001, capital_inicial=deposito)
        vuelta = calcular(
            normalizar_al_capital_base(a_escala, deposito), ohlcv, TIMEFRAME, fees=0.0001
        )

        for campo in ("sharpe_ratio", "max_drawdown", "total_return", "profit_factor"):
            assert getattr(vuelta, campo) == pytest.approx(getattr(grande, campo), rel=1e-9)

    def test_el_expectancy_vuelve_a_la_base_de_python(self, caso):
        from team_agent.mt5.metricas import CAPITAL_INICIAL, normalizar_al_capital_base

        ohlcv, _, ops = caso
        deposito = 100_000.0
        factor = deposito / CAPITAL_INICIAL
        a_escala = [
            Operacion(**{**o.__dict__, "tamano": o.tamano * factor}) for o in ops
        ]

        original = calcular(ops, ohlcv, TIMEFRAME, fees=0.0001)
        vuelta = calcular(
            normalizar_al_capital_base(a_escala, deposito), ohlcv, TIMEFRAME, fees=0.0001
        )

        assert vuelta.expectancy == pytest.approx(original.expectancy, rel=1e-9)

    def test_deposito_invalido_es_error(self, caso):
        from team_agent.mt5.metricas import normalizar_al_capital_base

        _, _, ops = caso
        with pytest.raises(ValueError, match="positivo"):
            normalizar_al_capital_base(ops, 0.0)
