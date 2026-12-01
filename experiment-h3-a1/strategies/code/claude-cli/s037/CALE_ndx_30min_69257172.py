import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_periodo": (10, 30, "int"),
    "k_entrada": (0.4, 1.2, "float"),
    "vol_lookback": (20, 60, "int"),
    "k_take_profit": (0.3, 0.9, "float"),
    "k_stop": (0.8, 1.8, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_periodo, k_entrada, vol_lookback, k_take_profit, k_stop):
    idx = df.index
    tr = _true_range(df)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    bar_return = df["close"] - df["open"]

    time_ny = idx.tz_convert("America/New_York") if idx.tz is not None else idx
    hour = pd.Series(time_ny.hour, index=idx)
    minute = pd.Series(time_ny.minute, index=idx)
    is_open_bar = (hour == 9) & (minute == 30)
    is_exit_window = (hour == 12) & (minute == 0)

    same_time_key = hour.astype(str) + ":" + minute.astype(str)
    vol_median = (
        df["volume"]
        .groupby(same_time_key)
        .transform(lambda s: s.rolling(vol_lookback, min_periods=max(5, vol_lookback // 2)).median().shift(1))
    )

    norm_return = bar_return / atr.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["norm_return"] = norm_return
    out["volume_median_same_hour"] = vol_median
    out["is_open_bar"] = is_open_bar
    out["is_exit_window"] = is_exit_window
    out["k_entrada_threshold"] = -k_entrada
    out["k_take_profit_level"] = k_take_profit
    out["k_stop_level"] = -k_stop
    return out


def generate_signals(df, atr_periodo, k_entrada, vol_lookback, k_take_profit, k_stop):
    ind = indicators(df, atr_periodo, k_entrada, vol_lookback, k_take_profit, k_stop)

    entries = (
        ind["is_open_bar"]
        & (ind["norm_return"] < -k_entrada)
        & (df["volume"] > ind["volume_median_same_hour"])
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    atr = ind["atr"].to_numpy()
    close = df["close"].to_numpy()
    entries_np = entries.to_numpy()
    exit_window_np = ind["is_exit_window"].to_numpy()

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            current_atr = entry_atr
            move = close[i] - entry_price
            take_profit_hit = (not np.isnan(current_atr)) and move >= k_take_profit * current_atr
            stop_hit = (not np.isnan(current_atr)) and move <= -k_stop * current_atr
            time_exit = exit_window_np[i]

            if take_profit_hit or stop_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if (not in_position) and entries_np[i]:
            in_position = True
            entry_price = close[i]
            entry_atr = atr[i]

    return entries, exits