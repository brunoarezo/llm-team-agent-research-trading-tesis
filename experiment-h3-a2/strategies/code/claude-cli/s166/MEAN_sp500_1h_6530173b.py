import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (100, 500, "int"),
    "atr_n": (7, 30, "int"),
    "look_n": (10, 60, "int"),
    "pull_atr": (0.5, 3.0, "float"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, trend_n, atr_n, look_n, pull_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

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

    roll_max_close = close.rolling(look_n, min_periods=look_n).max()
    pullback_atr = (roll_max_close - close) / atr.replace(0, np.nan)

    # Se asume que el índice está en hora local del mercado estadounidense
    # (America/New_York), como es habitual en datos horarios de sp500.
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["roll_max_close"] = roll_max_close
    out["pullback_atr"] = pullback_atr
    out["hour"] = hour
    return out


def generate_signals(df, trend_n, atr_n, look_n, pull_atr, hold_bars):
    ind = indicators(df, trend_n, atr_n, look_n, pull_atr, hold_bars)

    close = df["close"]
    sma_trend = ind["sma_trend"]
    roll_max_close = ind["roll_max_close"]
    pullback_atr = ind["pullback_atr"]
    hour = ind["hour"]

    trend_ok = close > sma_trend
    pullback_ok = pullback_atr > pull_atr
    # Evita la primera y la última hora de la sesión (apertura 9:30 y cierre 16:00 ET),
    # donde domina el desequilibrio de apertura/cierre y no el flujo de cobertura.
    time_ok = ~hour.isin([9, 15])

    raw_entry_signal = (trend_ok & pullback_ok & time_ok).fillna(False)

    n = len(df)
    close_arr = close.to_numpy()
    sma_arr = sma_trend.to_numpy()
    roll_max_arr = roll_max_close.to_numpy()
    raw_entry_arr = raw_entry_signal.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_target = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if (
                raw_entry_arr[i]
                and not np.isnan(roll_max_arr[i])
                and not np.isnan(sma_arr[i])
                and not np.isnan(close_arr[i])
            ):
                in_position = True
                entry_target = roll_max_arr[i]
                bars_in_trade = 0
                entries_arr[i] = True
        else:
            bars_in_trade += 1
            exit_now = False

            if not np.isnan(close_arr[i]) and close_arr[i] >= entry_target:
                exit_now = True
            elif bars_in_trade >= hold_bars:
                exit_now = True
            elif not np.isnan(sma_arr[i]) and not np.isnan(close_arr[i]) and close_arr[i] < sma_arr[i]:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_target = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits