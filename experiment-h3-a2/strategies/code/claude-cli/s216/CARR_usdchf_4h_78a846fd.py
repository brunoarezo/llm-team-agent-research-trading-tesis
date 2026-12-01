import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_lenta": (50, 250, "int"),
    "lookback": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "retro_max": (0.3, 2.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_lenta, lookback, atr_n, retro_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_lenta, min_periods=ma_lenta).mean()

    roll_max_close = close.rolling(lookback, min_periods=lookback).max()
    drawdown = roll_max_close - close

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    retro_norm = drawdown / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ma_lenta"] = ma
    out["roll_max_close"] = roll_max_close
    out["drawdown"] = drawdown
    out["atr"] = atr
    out["retro_norm"] = retro_norm
    return out


def generate_signals(df, ma_lenta, lookback, atr_n, retro_max, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, ma_lenta, lookback, atr_n, retro_max, hold_max)
    ma = ind["ma_lenta"]
    roll_max_close = ind["roll_max_close"]
    retro_norm = ind["retro_norm"]

    estructura_alcista = close > ma
    retroceso_somero = (retro_norm >= 0) & (retro_norm <= retro_max)
    vela_alcista = close > open_

    entries = (estructura_alcista & retroceso_somero & vela_alcista).fillna(False)

    objetivo_cumplido = close >= roll_max_close
    estructura_rota = close < ma

    valid = ma.notna() & roll_max_close.notna()
    exits_base = (objetivo_cumplido | estructura_rota) & valid
    exits_base = exits_base.fillna(False)

    # Salida adicional por tiempo máximo en posición (hold_max barras),
    # simulando una posición única acumulada desde cada entrada.
    n = len(df)
    exits = exits_base.copy()
    bars_in_pos = 0
    in_pos = False
    exits_arr = exits_base.to_numpy()
    entries_arr = entries.to_numpy()
    result_exit = exits_arr.copy()

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if bars_in_pos >= hold_max:
                result_exit[i] = True
        if result_exit[i]:
            in_pos = False
            bars_in_pos = 0
        if entries_arr[i] and not in_pos:
            in_pos = True
            bars_in_pos = 0

    exits = pd.Series(result_exit, index=df.index)

    return entries, exits