import numpy as np
import pandas as pd

PARAM_SPACE = {
    "cutoff_hour": (10, 30, "int"),
    "trend_n": (10, 50, "int"),
    "lookback_n": (5, 40, "int"),
    "pullback_max": (0.2, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, cutoff_hour, trend_n, lookback_n, pullback_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = true_range.rolling(14, min_periods=14).mean()

    # máximo de las lookback_n barras PREVIAS (excluye la barra actual, sin fuga)
    roll_max_prev = high.shift(1).rolling(lookback_n, min_periods=lookback_n).max()
    pullback = roll_max_prev - close

    effective_hour = cutoff_hour % 24
    is_cutoff_bar = pd.Series(
        (df.index.hour == effective_hour).astype(int), index=df.index
    )

    above_trend = close > sma_trend
    shallow_pullback = pullback < (pullback_max * atr14)

    signal_raw = (
        is_cutoff_bar.astype(bool) & above_trend & shallow_pullback
    ).astype(int)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr14": atr14,
            "roll_max_prev": roll_max_prev,
            "pullback": pullback,
            "is_cutoff_bar": is_cutoff_bar,
            "signal_raw": signal_raw,
        },
        index=df.index,
    )
    return out


def generate_signals(df, cutoff_hour, trend_n, lookback_n, pullback_max, hold_bars):
    ind = indicators(df, cutoff_hour, trend_n, lookback_n, pullback_max, hold_bars)

    close = df["close"].to_numpy()
    sma_trend = ind["sma_trend"].to_numpy()
    signal_raw = ind["signal_raw"].to_numpy().astype(bool)

    n = len(df)

    # la entrada ocurre en la apertura de la barra siguiente a la barra de señal
    entry_trigger = np.zeros(n, dtype=bool)
    entry_trigger[1:] = signal_raw[:-1]

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            trend_break = (not np.isnan(sma_trend[i])) and (close[i] < sma_trend[i])
            time_exit = bars_held >= hold_bars
            if trend_break or time_exit:
                exits[i] = True
                in_position = False
                bars_held = 0

        if (not in_position) and entry_trigger[i] and not exits[i]:
            entries[i] = True
            in_position = True
            bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s