import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (20, 100, "int"),
    "n_down": (2, 4, "int"),
    "pull_lookback": (10, 50, "int"),
    "pull_min": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_len, n_down, pull_lookback, pull_min, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    # Conteo de cierres bajistas consecutivos (close < close.shift(1))
    down_bar = (close < close.shift(1)).astype(int)
    # racha actual: reinicia a 0 cuando down_bar es 0
    grp = (down_bar == 0).cumsum()
    down_streak = down_bar.groupby(grp).cumsum()

    # ATR clásico sobre pull_lookback barras
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(pull_lookback, min_periods=pull_lookback).mean()

    # Retroceso desde el máximo de las últimas pull_lookback barras (usando solo datos pasados/actuales)
    roll_max_high = high.rolling(pull_lookback, min_periods=pull_lookback).max()
    pullback = roll_max_high - close
    pullback_atr_ratio = pullback / atr.replace(0, np.nan)

    # Máximo de cierres de las últimas n_down+1 barras PREVIAS (sin incluir la actual) para la salida
    exit_window = n_down + 1
    rolling_max_close_exit = close.shift(1).rolling(
        exit_window, min_periods=exit_window
    ).max()

    out = pd.DataFrame(
        {
            "ma": ma,
            "down_streak": down_streak.astype(float),
            "atr": atr,
            "pullback": pullback,
            "pullback_atr_ratio": pullback_atr_ratio,
            "rolling_max_close_exit": rolling_max_close_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_len, n_down, pull_lookback, pull_min, hold_max):
    ind = indicators(
        df,
        ma_len=ma_len,
        n_down=n_down,
        pull_lookback=pull_lookback,
        pull_min=pull_min,
        hold_max=hold_max,
    )
    close = df["close"]

    trend_intact = close > ind["ma"]
    pullback_cond = ind["down_streak"] >= n_down
    size_cond = ind["pullback_atr_ratio"] > pull_min

    entry_raw = (trend_intact & pullback_cond & size_cond).fillna(False).astype(bool)

    exit_breakout = (close > ind["rolling_max_close_exit"]).fillna(False).astype(bool)
    exit_trend_broken = (close < ind["ma"]).fillna(False).astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_raw_vals = entry_raw.to_numpy()
    exit_breakout_vals = exit_breakout.to_numpy()
    exit_trend_vals = exit_trend_broken.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_raw_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            hold_exit = bars_held >= hold_max
            if exit_breakout_vals[i] or exit_trend_vals[i] or hold_exit:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits