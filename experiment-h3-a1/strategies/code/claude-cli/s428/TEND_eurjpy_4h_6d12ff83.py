import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_len": (50, 350, "int"),
    "break_len": (10, 80, "int"),
    "slope_len": (5, 50, "int"),
    "exit_atr": (1.5, 5.0, "float"),
    "max_hold": (80, 350, "int"),
}

_ATR_LEN = 20  # ventana fija para ATR, usada en pendiente normalizada y en el chandelier de salida


def _ema(series, length):
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def _atr(df, length):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(span=length, adjust=False, min_periods=length).mean()


def indicators(df, slow_len, break_len, slope_len, exit_atr, max_hold):
    close = df["close"]

    ema_slow = _ema(close, slow_len)
    atr = _atr(df, _ATR_LEN)

    ema_slow_shift = ema_slow.shift(slope_len)
    denom = atr * slope_len
    slope_norm = (ema_slow - ema_slow_shift) / denom.replace(0.0, np.nan)

    # Máximo de los break_len cierres anteriores a la barra actual, excluyendo la propia barra.
    rolling_max_close = close.shift(1).rolling(window=break_len, min_periods=break_len).max()
    is_breakout = close >= rolling_max_close

    above_ema = close > ema_slow

    out = pd.DataFrame(index=df.index)
    out["ema_slow"] = ema_slow
    out["atr"] = atr
    out["slope_norm"] = slope_norm
    out["rolling_max_close"] = rolling_max_close
    out["is_breakout"] = is_breakout.astype(float)
    out["above_ema"] = above_ema.astype(float)
    return out


def generate_signals(df, slow_len, break_len, slope_len, exit_atr, max_hold):
    close = df["close"]
    ind = indicators(df, slow_len, break_len, slope_len, exit_atr, max_hold)

    ema_slow = ind["ema_slow"]
    atr = ind["atr"]
    slope_norm = ind["slope_norm"]
    above_ema = ind["above_ema"] > 0.5
    is_breakout = ind["is_breakout"] > 0.5

    entry_cond = above_ema & is_breakout & (slope_norm > 0)
    entry_cond = entry_cond.fillna(False)

    valid = ema_slow.notna() & atr.notna() & slope_norm.notna()
    entry_cond = entry_cond & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    max_close_since_entry = np.nan

    close_vals = close.to_numpy()
    ema_vals = ema_slow.to_numpy()
    atr_vals = atr.to_numpy()
    entry_vals = entry_cond.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                max_close_since_entry = close_vals[i]
        else:
            bars_in_trade += 1
            if close_vals[i] > max_close_since_entry or np.isnan(max_close_since_entry):
                max_close_since_entry = close_vals[i]

            a = atr_vals[i]
            trailing_stop = (
                max_close_since_entry - exit_atr * a
                if not np.isnan(a)
                else -np.inf
            )

            ema_cross_down = (
                not np.isnan(ema_vals[i]) and close_vals[i] < ema_vals[i]
            )

            exit_cond = (
                (close_vals[i] < trailing_stop)
                or ema_cross_down
                or (bars_in_trade >= max_hold)
            )

            if exit_cond:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                max_close_since_entry = np.nan

    return entries, exits