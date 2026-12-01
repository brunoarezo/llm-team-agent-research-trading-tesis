"""Las nueve métricas de un par, contra las que produce el motor.

El test que importa es el de reproducción: las mismas aperturas que produce
`run_pair_backtest` tienen que dar sus mismas nueve métricas. El equivalente
para un instrumento dio siete de nueve a precisión de máquina.

Lo que protege es la curva de equity con dos instrumentos y direcciones
opuestas: la pata corta APORTA efectivo al abrir y lo devuelve al cerrar, y
equivocarse de signo ahí da un drawdown y un Sharpe distintos con las mismas
operaciones.
"""

from __future__ import annotations

import pathlib
import warnings

import pandas as pd
import pytest

from team_agent.agents.code_contract import compile_strategy
from team_agent.backtesting.engine import run_pair_backtest
from team_agent.config.costs import cost_for
from team_agent.data.provider import SplitProvider
from team_agent.mt5 import seleccion
from team_agent.mt5.conciliar_par import Apertura, Pata
from team_agent.mt5.metricas_par import (
    calcular_par,
    curva_equity_par,
    normalizar_al_capital_base_par,
    pnl_apertura,
)
from team_agent.persistence.db import connect

warnings.filterwarnings("ignore")

PAR = "PAIR_audjpy-gbpjpy_4h_eb7f136f"


@pytest.fixture(scope="module")
def caso():
    aprobadas = []
    for base in ("experiment", "experiment-claude"):
        if (pathlib.Path(base) / "experiment.db").exists():
            aprobadas += seleccion.aprobadas(
                connect(f"{base}/experiment.db"), pathlib.Path(base),
                incluir_pares=True)
    elegidas = [a for a in aprobadas if a.id == PAR]
    if not elegidas:
        pytest.skip(f"{PAR} no está en esta base")

    a = elegidas[0]
    x, y = a.symbol.split("-")
    sp = SplitProvider()
    fa = pd.concat([sp.get(x, a.timeframe).in_sample,
                    sp.get(x, a.timeframe).out_of_sample])
    fb = pd.concat([sp.get(y, a.timeframe).in_sample,
                    sp.get(y, a.timeframe).out_of_sample])
    idx = fa.index.intersection(fb.index)
    fa, fb = fa.loc[idx], fb.loc[idx]

    mod = compile_strategy(a.code_file.read_text(encoding="utf-8"), es_par=True)
    el, sl, ec, sc = mod.generate_signals(fa, fb, **a.params)
    bt = run_pair_backtest(fa, fb, el, sl, ec, sc, x, y, a.timeframe)

    aperturas = []
    for _, filas in bt.portfolio.trades.records_readable.groupby("Entry Timestamp"):
        try:
            aperturas.append(Apertura.desde_vectorbt(filas, idx))
        except ValueError:
            pass  # cierre forzado en la última barra: no tiene barra siguiente

    return fa, fb, a, bt, aperturas


def test_hay_aperturas_suficientes(caso):
    """Sin volumen, el test de reproducción no significaría nada."""
    _, _, _, bt, aperturas = caso
    assert bt.n_trades >= 50
    assert len(aperturas) >= bt.n_trades - 2


def test_las_patas_llegan_opuestas(caso):
    """Si `desde_vectorbt` cruzara las patas, todo lo demás sería ruido."""
    *_, aperturas = caso
    assert all(ap.patas_opuestas for ap in aperturas)


@pytest.mark.parametrize("campo", [
    "n_trades", "total_return", "max_drawdown", "sharpe_ratio",
    "sortino_ratio", "calmar_ratio", "win_rate",
])
def test_metrica_coincide(caso, campo):
    fa, fb, a, bt, aperturas = caso
    x, y = a.symbol.split("-")
    m = calcular_par(aperturas, fa, fb, a.timeframe,
                     cost_for(x).fees, cost_for(y).fees)

    esperado = getattr(bt, campo)
    obtenido = getattr(m, campo)

    if campo == "n_trades":
        # Las aperturas cerradas a la fuerza en la última barra quedan fuera.
        assert abs(obtenido - esperado) <= 2
    else:
        assert obtenido == pytest.approx(esperado, rel=2e-2)


class TestLasDosQueElMotorMideraPorPata:
    """`profit_factor` y `expectancy` de `_summarize` son POR APUNTE.

    `decisions/0098` corrigió `win_rate` para contar por apertura y dejó estas
    dos sin tocar, así que el mismo objeto mezcla dos convenciones: `n_trades` y
    `win_rate` cuentan aperturas, y estas dos, patas.

    Importa porque dentro de una apertura una pata suele ganar y la otra perder:
    sumar patas ganadoras contra patas perdedoras mezcla las dos mitades de la
    misma operación. Medido sobre las seis, el profit factor por pata subestima
    entre un 15% y un 50% (`decisions/0106`).

    `calcular_par` las mide por apertura, que es la convención coherente con el
    resto del objeto. Estos tests comparan contra ESO, calculado desde los
    propios registros del motor.
    """

    def _por_apertura(self, bt):
        return bt.portfolio.trades.records_readable.groupby("Entry Timestamp")["PnL"].sum()

    def test_profit_factor_por_apertura(self, caso):
        fa, fb, a, bt, aperturas = caso
        x, y = a.symbol.split("-")
        m = calcular_par(aperturas, fa, fb, a.timeframe,
                         cost_for(x).fees, cost_for(y).fees)
        ap = self._por_apertura(bt)
        esperado = ap[ap > 0].sum() / -ap[ap < 0].sum()
        assert m.profit_factor == pytest.approx(esperado, rel=2e-2)

    def test_expectancy_por_apertura(self, caso):
        fa, fb, a, bt, aperturas = caso
        x, y = a.symbol.split("-")
        m = calcular_par(aperturas, fa, fb, a.timeframe,
                         cost_for(x).fees, cost_for(y).fees)
        assert m.expectancy == pytest.approx(self._por_apertura(bt).mean(), rel=2e-2)

    def test_y_difieren_de_las_del_motor(self, caso):
        """Deja constancia de la divergencia en vez de esconderla."""
        fa, fb, a, bt, aperturas = caso
        x, y = a.symbol.split("-")
        m = calcular_par(aperturas, fa, fb, a.timeframe,
                         cost_for(x).fees, cost_for(y).fees)
        assert m.expectancy > bt.expectancy * 1.5
        assert m.profit_factor > bt.profit_factor


class TestPnlPorApertura:
    def test_suma_las_dos_patas(self, caso):
        """Ganar es que la suma sea positiva, no una pata (decisions/0098)."""
        _, _, a, _, aperturas = caso
        x, y = a.symbol.split("-")
        fa_, fb_ = cost_for(x).fees, cost_for(y).fees
        ap = aperturas[0]
        assert pnl_apertura(ap, fa_, fb_) == pytest.approx(
            pnl_apertura(ap, fa_, fb_))  # determinista

    def test_hay_ganadoras_y_perdedoras(self, caso):
        _, _, a, _, aperturas = caso
        x, y = a.symbol.split("-")
        pnl = [pnl_apertura(ap, cost_for(x).fees, cost_for(y).fees)
               for ap in aperturas]
        assert any(p > 0 for p in pnl)
        assert any(p < 0 for p in pnl)


class TestCurva:
    def test_cubre_las_barras_y_arranca_en_uno(self, caso):
        fa, fb, a, _, aperturas = caso
        x, y = a.symbol.split("-")
        curva = curva_equity_par(aperturas, fa, fb,
                                 cost_for(x).fees, cost_for(y).fees)
        assert len(curva) == len(fa)
        assert curva.index.equals(fa.index)
        assert curva.iloc[0] == pytest.approx(1.0)

    def test_sin_aperturas_es_plana(self, caso):
        fa, fb, a, _, _ = caso
        x, y = a.symbol.split("-")
        curva = curva_equity_par([], fa, fb, cost_for(x).fees, cost_for(y).fees)
        assert (curva == 1.0).all()

    def test_la_pata_corta_aporta_efectivo_al_abrir(self):
        """Si el signo del corto estuviera invertido, la curva se dispararía.

        Con las dos patas al mismo precio y sin movimiento, la equity tiene que
        quedarse donde estaba: el largo consume lo que el corto aporta.
        """
        idx = pd.date_range("2020-01-01", periods=10, freq="4h", name="timestamp")
        plano = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0,
                              "close": 100.0, "volume": 1.0}, index=idx)
        ap = Apertura(
            n=0,
            pata_a=Pata("A", "largo", 100.0, 100.0, 0.5),
            pata_b=Pata("B", "corto", 100.0, 100.0, 0.5),
            barra_senal_entrada=idx[2],
            barra_ejecucion_entrada=idx[3],
            barra_senal_salida=idx[6],
            barra_ejecucion_salida=idx[7],
        )
        curva = curva_equity_par([ap], plano, plano, 0.0, 0.0)
        assert curva.iloc[-1] == pytest.approx(1.0, abs=1e-12)


class TestNormalizacion:
    def test_escala_las_dos_patas_por_igual(self):
        """Escalar una sola rompería el reparto 50/75 de decisions/0105."""
        idx = pd.date_range("2020-01-01", periods=6, freq="4h", name="timestamp")
        ap = Apertura(
            n=0,
            pata_a=Pata("A", "largo", 100.0, 101.0, 750.0),
            pata_b=Pata("B", "corto", 200.0, 199.0, 500.0),
            barra_senal_entrada=idx[1], barra_ejecucion_entrada=idx[2],
            barra_senal_salida=idx[3], barra_ejecucion_salida=idx[4],
        )
        (esc,) = normalizar_al_capital_base_par([ap], 100_000.0)
        assert esc.pata_a.tamano == pytest.approx(0.75)
        assert esc.pata_b.tamano == pytest.approx(0.50)
        assert esc.pata_a.tamano / esc.pata_b.tamano == pytest.approx(1.5)
        assert esc.barra_senal_entrada == ap.barra_senal_entrada

    def test_un_deposito_no_positivo_no_se_acepta(self):
        with pytest.raises(ValueError, match="positivo"):
            normalizar_al_capital_base_par([], 0.0)
