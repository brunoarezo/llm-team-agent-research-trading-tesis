import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_len": (12, 28, "int"),
    "buffer_atr": (0.1, 0.4, "float"),
    "exit_len": (5, 11, "int"),
}


def _atr(df, period=20):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def indicators(df, don_len, buffer_atr, exit_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr20 = _atr(df, 20)

    # Maximo de los don_len highs previos a la barra actual (excluyendo la actual)
    donchian_high = high.shift(1).rolling(window=don_len, min_periods=don_len).max()

    # Minimo de los exit_len lows previos a la barra actual (excluyendo la actual)
    exit_low = low.shift(1).rolling(window=exit_len, min_periods=exit_len).min()

    sma100 = close.rolling(window=100, min_periods=100).mean()

    breakout_level = donchian_high + buffer_atr * atr20
    displacement = close - donchian_high

    out = pd.DataFrame(
        {
            "atr20": atr20,
            "donchian_high": donchian_high,
            "breakout_level": breakout_level,
            "displacement": displacement,
            "sma100": sma100,
            "exit_low": exit_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, don_len, buffer_atr, exit_len):
    close = df["close"]
    ind = indicators(df, don_len, buffer_atr, exit_len)

    breakout_level = ind["breakout_level"]
    sma100 = ind["sma100"]
    exit_low = ind["exit_low"]
    atr20 = ind["atr20"]

    valid_entry = breakout_level.notna() & sma100.notna()
    entry_signal = (close > breakout_level) & (close > sma100) & valid_entry

    valid_exit_trend = exit_low.notna()
    exit_signal_trend = (close < exit_low) & valid_exit_trend

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    entry_arr = entry_signal.to_numpy()
    exit_trend_arr = exit_signal_trend.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr20.to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            stop_hit = (
                not np.isnan(entry_price)
                and not np.isnan(entry_atr)
                and close_arr[i] <= entry_price - 3.5 * entry_atr
            )
            if exit_trend_arr[i] or stop_hit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
        else:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i] if not np.isnan(atr_arr[i]) else np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits