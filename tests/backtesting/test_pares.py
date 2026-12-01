"""Backtesting de pares: una pata larga y otra corta a la vez.

Lo que se fija aquí es lo que puede romperse en silencio: el reparto del
efectivo entre patas, el conteo de operaciones y la ejecución en la barra
siguiente (decisions/0043).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from team_agent.backtesting.engine import run_backtest, run_pair_backtest


def marco(precios, desde="2020-01-01") -> pd.DataFrame:
    idx = pd.date_range(desde, periods=len(precios), freq="h")
    c = pd.Series(precios, index=idx, dtype=float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0})


@pytest.fixture
def par():
    """Dos series con un spread que revierte a la media."""
    n = 1500
    rng = np.random.default_rng(0)
    comun = np.cumsum(rng.normal(0, 1, n))
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = spread[i - 1] * 0.98 + rng.normal(0, 1)
    return marco(100 + comun + spread / 2), marco(100 + comun - spread / 2)


def señales_z(a, b, entrada=2.0, salida=0.5, ventana=100):
    s = a["close"] - b["close"]
    z = (s - s.rolling(ventana).mean()) / s.rolling(ventana).std()
    return (
        (z < -entrada).fillna(False),          # spread barato: largo el spread
        (z.abs() < salida).fillna(False),
        (z > entrada).fillna(False),           # spread caro: corto el spread
        (z.abs() < salida).fillna(False),
    )


class TestRepartoEntreLasPatas:
    def test_las_dos_patas_operan_por_igual(self, par):
        """Con efectivo compartido y sin tamaño explícito, la primera columna
        se lo lleva todo: medido, 27 operaciones en una pata y 11 en la otra."""
        a, b = par
        r = run_pair_backtest(a, b, *señales_z(a, b), "eurusd", "gbpusd", "1h")

        t = r.portfolio.trades.records_readable
        por_columna = t["Column"].value_counts()
        assert len(por_columna) == 2, "una de las patas no operó"
        assert por_columna.iloc[0] == por_columna.iloc[1], (
            f"reparto desigual entre patas: {por_columna.to_dict()}"
        )

    def test_hay_tantas_largas_como_cortas(self, par):
        """Un par es simétrico por construcción: si no lo es, el signo falla."""
        a, b = par
        r = run_pair_backtest(a, b, *señales_z(a, b), "eurusd", "gbpusd", "1h")
        d = r.portfolio.trades.records_readable["Direction"].value_counts()
        assert set(d.index) == {"Long", "Short"}
        assert d["Long"] == d["Short"]


class TestConteoDeOperaciones:
    def test_una_operacion_del_par_cuenta_UNA_vez(self, par):
        """Cada operación deja dos apuntes, uno por pata.

        Contar apuntes duplicaría la cifra frente a una estrategia de un solo
        instrumento, y el piso de evidencia es el mismo para todas: sería
        relajar el listón solo para los pares.
        """
        a, b = par
        r = run_pair_backtest(a, b, *señales_z(a, b), "eurusd", "gbpusd", "1h")
        apuntes = int(r.portfolio.trades.count())

        assert apuntes == 2 * r.n_trades, (
            f"{apuntes} apuntes para {r.n_trades} operaciones: no cuadra"
        )

    def test_una_estrategia_de_un_instrumento_sigue_contando_apuntes(self, par):
        a, _ = par
        ent = pd.Series(False, index=a.index); ent.iloc[[10, 200, 400]] = True
        sal = pd.Series(False, index=a.index); sal.iloc[[50, 260, 500]] = True
        r = run_backtest(a, ent, sal, "eurusd", "1h")
        assert r.n_trades == int(r.portfolio.trades.count()) == 3


class TestAntiLookahead:
    def test_se_ejecuta_en_la_apertura_siguiente(self, par):
        """La misma regla que en una sola pata: la señal de `i` se llena en
        la apertura de `i+1`."""
        a, b = par
        r = run_pair_backtest(a, b, *señales_z(a, b), "eurusd", "gbpusd", "1h")
        t = r.portfolio.trades.records_readable
        fila = t.iloc[0]
        columna = "close" if fila["Column"] == "A" else "close"
        marco_pata = a if fila["Column"] == "A" else b
        siguiente = marco_pata["open"].shift(-1).loc[fila["Entry Timestamp"]]
        assert fila["Avg Entry Price"] == pytest.approx(siguiente, rel=1e-9)

    def test_la_ultima_barra_no_puede_abrir(self, par):
        """No tiene barra siguiente donde ejecutarse."""
        a, b = par
        n = len(a)
        ent = pd.Series(False, index=a.index); ent.iloc[n - 1] = True
        vacio = pd.Series(False, index=a.index)
        r = run_pair_backtest(a, b, ent, vacio, vacio, vacio,
                              "eurusd", "gbpusd", "1h")
        assert r.n_trades == 0


class TestCostes:
    def test_cada_pata_paga_su_propio_coste(self, par):
        """Dos instrumentos, dos spreads distintos."""
        a, b = par
        barato = run_pair_backtest(a, b, *señales_z(a, b), "eurusd", "gbpusd", "1h")
        caro = run_pair_backtest(a, b, *señales_z(a, b), "eurusd", "gbpusd", "1h",
                                 cost_multiplier=3.0)
        assert caro.total_return < barato.total_return

    def test_el_estres_de_costes_afecta_a_las_dos_patas(self, par):
        a, b = par
        base = run_pair_backtest(a, b, *señales_z(a, b), "xauusd", "xagusd", "1h")
        doble = run_pair_backtest(a, b, *señales_z(a, b), "xauusd", "xagusd", "1h",
                                  cost_multiplier=2.0)
        assert doble.sharpe_ratio < base.sharpe_ratio


class TestWinRate:
    def test_nunca_supera_uno(self, par):
        """El numerador contaba patas y el denominador aperturas: con más
        patas ganadoras sueltas que aperturas, salía un win_rate > 100%
        (visto en producción: 111,5%, y hasta 150,5% en el histórico)."""
        a, b = par
        r = run_pair_backtest(a, b, *señales_z(a, b), "eurusd", "gbpusd", "1h")
        assert 0.0 <= r.win_rate <= 1.0

    def test_cuenta_la_apertura_neta_no_la_pata_suelta(self, par):
        """Ganar la operación es que la suma de las dos patas sea positiva,
        no que una pata individual lo sea."""
        a, b = par
        r = run_pair_backtest(a, b, *señales_z(a, b), "eurusd", "gbpusd", "1h")
        t = r.portfolio.trades.records_readable
        pnl_por_apertura = t.groupby("Entry Timestamp")["PnL"].sum()
        esperado = (pnl_por_apertura > 0).sum() / len(pnl_por_apertura)
        assert r.win_rate == pytest.approx(esperado)


class TestValidaciones:
    def test_exige_los_dos_marcos_alineados(self, par):
        a, b = par
        with pytest.raises(ValueError, match="alineados"):
            run_pair_backtest(a, b.iloc[:-10], *señales_z(a, b),
                              "eurusd", "gbpusd", "1h")

    def test_rechaza_un_timeframe_desconocido(self, par):
        a, b = par
        with pytest.raises(ValueError, match="Timeframe"):
            run_pair_backtest(a, b, *señales_z(a, b), "eurusd", "gbpusd", "1d")

    def test_sin_señales_no_hay_operaciones(self, par):
        a, b = par
        vacio = pd.Series(False, index=a.index)
        r = run_pair_backtest(a, b, vacio, vacio, vacio, vacio,
                              "eurusd", "gbpusd", "1h")
        assert r.n_trades == 0
