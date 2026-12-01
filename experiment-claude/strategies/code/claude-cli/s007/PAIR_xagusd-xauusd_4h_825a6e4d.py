import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mom_slow": (20, 200, "int"),
    "mom_fast": (5, 40, "int"),
    "channel_bars": (5, 60, "int"),
}


def _log_spread(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    spread = np.log(close_a) - np.log(close_b)
    return spread.sort_index()


def indicators(df_a, df_b, mom_slow, mom_fast, channel_bars):
    spread = _log_spread(df_a, df_b)

    ma_slow = spread.rolling(window=mom_slow, min_periods=mom_slow).mean()
    spread_lag_fast = spread.shift(mom_fast)

    # Canal de entrada: maximo de las barras cerradas ANTERIORES a la actual
    # (excluye la barra actual desplazando 1 antes de aplicar rolling).
    rolling_max_entry = spread.shift(1).rolling(window=channel_bars, min_periods=channel_bars).max()
    rolling_min_exit = spread.shift(1).rolling(window=channel_bars, min_periods=channel_bars).min()

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["ma_slow"] = ma_slow
    out["spread_lag_fast"] = spread_lag_fast
    out["rolling_max_entry"] = rolling_max_entry
    out["rolling_min_exit"] = rolling_min_exit
    out["momentum_fast"] = spread - spread_lag_fast
    out["above_ma_slow"] = spread > ma_slow
    out["below_ma_slow"] = spread < ma_slow

    return out


def generate_signals(df_a, df_b, mom_slow, mom_fast, channel_bars):
    ind = indicators(df_a, df_b, mom_slow, mom_fast, channel_bars)

    spread = ind["spread"]
    ma_slow = ind["ma_slow"]
    momentum_fast = ind["momentum_fast"]
    rolling_max_entry = ind["rolling_max_entry"]
    rolling_min_exit = ind["rolling_min_exit"]

    valid = ma_slow.notna() & momentum_fast.notna() & rolling_max_entry.notna() & rolling_min_exit.notna()

    entradas_largo = (
        (spread > ma_slow)
        & (momentum_fast > 0)
        & (spread > rolling_max_entry)
        & valid
    ).fillna(False)

    salidas_largo = (
        (spread < ma_slow)
        | (spread < rolling_min_exit)
    ).fillna(False)

    # Estrategia direccional: solo se opera el lado largo del spread
    # (plata liderando el impulso frente al oro). No hay lado corto.
    entradas_corto = pd.Series(False, index=spread.index)
    salidas_corto = pd.Series(False, index=spread.index)

    # Garantiza exclusividad entre entradas_largo y entradas_corto (corto siempre False)
    entradas_largo = entradas_largo & ~entradas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto