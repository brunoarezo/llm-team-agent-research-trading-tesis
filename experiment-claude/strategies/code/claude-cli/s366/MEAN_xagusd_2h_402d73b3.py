import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "ma_len": (50, 250, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, n_down, ma_len, hold_bars):
    close = df["close"]

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    # Conteo de cierres descendentes consecutivos (close[i] < close[i-1])
    down_step = (close < close.shift(1)).astype(float)
    # racha de pasos descendentes consecutivos que terminan en la barra actual
    down_run = down_step.copy()
    for i in range(1, len(down_run)):
        if down_step.iloc[i] == 1:
            down_run.iloc[i] = down_run.iloc[i - 1] + 1
        else:
            down_run.iloc[i] = 0

    above_ma = (close > ma).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["down_run"] = down_run
    out["above_ma"] = above_ma
    return out


def generate_signals(df, n_down, ma_len, hold_bars):
    close = df["close"]
    ind = indicators(df, n_down, ma_len, hold_bars)
    down_run = ind["down_run"]
    ma = ind["ma"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # cierre previo al inicio del tramo descendente: close[i - n_down]
    prev_close_before_run = close.shift(n_down)

    setup = (down_run >= n_down) & (close > ma) & ma.notna()

    in_position = False
    entry_idx = -1
    ref_close = np.nan  # cierre previo al tramo descendente, fijado al entrar

    for i in range(n):
        if not in_position:
            if setup.iloc[i] and i + 1 < n:
                # entra en la apertura de la barra siguiente
                entries.iloc[i + 1] = True
                in_position = True
                entry_idx = i + 1
                ref_close = prev_close_before_run.iloc[i]
        else:
            bars_held = i - entry_idx
            cond_time = bars_held >= hold_bars
            cond_price = (not np.isnan(ref_close)) and (close.iloc[i] > ref_close)
            if cond_price or cond_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                ref_close = np.nan

    return entries, exits