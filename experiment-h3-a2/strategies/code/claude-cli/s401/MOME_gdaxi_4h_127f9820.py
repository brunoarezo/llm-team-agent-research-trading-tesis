import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_len": (20, 300, "int"),
    "range_len": (5, 50, "int"),
    "pos_thr": (0.5, 0.95, "float"),
    "mom_len": (3, 40, "int"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, sma_len, range_len, pos_thr, mom_len, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_len, min_periods=sma_len).mean()

    roll_max = high.rolling(range_len, min_periods=range_len).max()
    roll_min = low.rolling(range_len, min_periods=range_len).min()
    denom = (roll_max - roll_min).replace(0.0, np.nan)
    close_pos = (close - roll_min) / denom

    mom_ret = close.pct_change(mom_len)

    out = pd.DataFrame(
        {
            "sma": sma,
            "close_pos": close_pos,
            "mom_ret": mom_ret,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_len, range_len, pos_thr, mom_len, hold_bars):
    ind = indicators(df, sma_len, range_len, pos_thr, mom_len, hold_bars)

    close = df["close"]
    sma = ind["sma"]
    close_pos = ind["close_pos"]
    mom_ret = ind["mom_ret"]

    # Condiciones evaluadas con el cierre de la barra ya cerrada (previa),
    # la entrada/salida real se ejecuta en la apertura de la barra siguiente
    # al desplazar una posición hacia adelante (shift(1)).
    cond_trend = close > sma
    cond_pos = close_pos > pos_thr
    cond_mom = mom_ret > 0

    entry_signal = (cond_trend & cond_pos & cond_mom).shift(1).fillna(False).astype(bool)

    exit_trend = (close < sma).shift(1).fillna(False).astype(bool)
    exit_pos = (close_pos < 0.35).shift(1).fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = entry_signal.to_numpy()
    exit_trend_vals = exit_trend.to_numpy()
    exit_pos_vals = exit_pos.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if bars_in_trade >= hold_bars or exit_trend_vals[i] or exit_pos_vals[i]:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits