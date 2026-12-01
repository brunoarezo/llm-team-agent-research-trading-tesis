import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ultimas_n": (2, 8, "int"),
    "hora_entrada": (19, 21, "int"),
    "hold_bars": (6, 30, "int"),
    "stop_k": (1.0, 4.0, "float"),
    "vol_lookback": (100, 300, "int"),
}


def indicators(df, ultimas_n, hora_entrada, hold_bars, stop_k, vol_lookback):
    hour = df.index.hour
    dow = df.index.dayofweek  # viernes = 4

    ret_n = df["close"].pct_change(ultimas_n)

    vol_median = (
        df["volume"]
        .rolling(vol_lookback, min_periods=vol_lookback // 2)
        .median()
    )

    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    is_friday_window = pd.Series(
        (dow == 4) & (hour == hora_entrada), index=df.index
    )

    out = pd.DataFrame(
        {
            "ret_n": ret_n,
            "volume": df["volume"],
            "vol_median": vol_median,
            "atr14": atr14,
            "is_friday_window": is_friday_window.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ultimas_n, hora_entrada, hold_bars, stop_k, vol_lookback):
    ind = indicators(df, ultimas_n, hora_entrada, hold_bars, stop_k, vol_lookback)

    hour = df.index.hour
    dow = df.index.dayofweek

    is_friday_window = (dow == 4) & (hour == hora_entrada)
    ret_negative = ind["ret_n"] < 0
    liquidity_gap = ind["volume"] < ind["vol_median"]

    entry_condition = is_friday_window & ret_negative & liquidity_gap
    entry_condition = entry_condition.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_vals = ind["atr14"].values
    entry_idx_list = np.where(entry_condition.values)[0]

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_since_entry = 0
    exit_target_idx = -1

    for i in range(n):
        if not in_position and i in entry_idx_list:
            if not np.isnan(atr_vals[i]) and atr_vals[i] > 0:
                entries.iloc[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr_vals[i]
                bars_since_entry = 0
                exit_target_idx = i + hold_bars

        elif in_position:
            bars_since_entry += 1
            stop_hit = (entry_price - close[i]) > (stop_k * entry_atr)
            time_exit = i >= exit_target_idx

            if stop_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_since_entry = 0
                exit_target_idx = -1

    return entries, exits