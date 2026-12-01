import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_trend": (50, 300, "int"),     # media movil larga: filtro de tendencia de carry alcista
    "n_bars": (2, 20, "int"),         # ventana del retorno acumulado (magnitud del retroceso)
    "k": (0.5, 3.0, "float"),         # multiplo de la dispersion propia para disparar la entrada
    "exit_ma": (3, 30, "int"),        # media movil corta: umbral de reversion para salir
    "hold_max": (5, 60, "int"),       # maximo de barras en posicion
}

_DISP_WINDOW = 252  # ventana larga fija para normalizar la dispersion de los retornos de n barras


def indicators(df, ma_trend, n_bars, k, exit_ma, hold_max):
    close = df["close"]

    sma_trend = close.rolling(ma_trend, min_periods=ma_trend).mean()
    sma_exit = close.rolling(exit_ma, min_periods=exit_ma).mean()

    ret_n = close.pct_change(n_bars)
    min_disp_periods = max(n_bars * 3, 20)
    ret_n_std = ret_n.rolling(_DISP_WINDOW, min_periods=min_disp_periods).std()

    threshold = -k * ret_n_std

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "sma_exit": sma_exit,
            "ret_n": ret_n,
            "ret_n_std": ret_n_std,
            "threshold": threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_trend, n_bars, k, exit_ma, hold_max):
    ind = indicators(df, ma_trend, n_bars, k, exit_ma, hold_max)
    close = df["close"]

    trend_ok = close > ind["sma_trend"]
    oversold = ind["ret_n"] < ind["threshold"]
    entries = (trend_ok & oversold).fillna(False).astype(bool)

    recovered = (close > ind["sma_exit"]).fillna(False)

    # bars desde la ultima entrada, sin usar informacion futura: cumsum de entradas
    # define el "tramo" de posicion actual y cumcount cuenta barras dentro de ese tramo.
    entry_group = entries.astype(int).cumsum()
    bars_since_entry = close.groupby(entry_group).cumcount()
    in_a_trade = entry_group > 0

    hold_exit = in_a_trade & (bars_since_entry >= hold_max)

    exits = ((recovered | hold_exit) & in_a_trade).fillna(False).astype(bool)

    return entries, exits