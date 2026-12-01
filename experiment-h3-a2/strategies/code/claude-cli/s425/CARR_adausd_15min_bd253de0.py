import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (12, 100, "int"),
    "vol_pct_entry": (0.15, 0.45, "float"),
    "vol_pct_exit": (0.6, 0.95, "float"),
    "trend_ma": (80, 400, "int"),
    "hold_max": (6, 70, "int"),
}


def indicators(df, vol_lookback, vol_pct_entry, vol_pct_exit, trend_ma, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_lookback).std()

    # percentil rolling de la varianza realizada dentro de sus 500 lecturas previas
    # (no incluye la lectura actual en la ventana de referencia -> sin fuga)
    ref_window = 500
    vol_percentile = realized_vol.rolling(ref_window).apply(
        lambda x: (x.iloc[:-1] <= x.iloc[-1]).mean() if len(x) > 1 else np.nan,
        raw=False,
    )

    trend_sma = close.rolling(trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["trend_sma"] = trend_sma
    out["close"] = close
    return out


def generate_signals(df, vol_lookback, vol_pct_entry, vol_pct_exit, trend_ma, hold_max):
    ind = indicators(df, vol_lookback, vol_pct_entry, vol_pct_exit, trend_ma, hold_max)

    close = ind["close"]
    vol_percentile = ind["vol_percentile"]
    trend_sma = ind["trend_sma"]

    vol_cheap = vol_percentile <= vol_pct_entry
    vol_expensive = vol_percentile >= vol_pct_exit
    uptrend = close > trend_sma
    downtrend = close < trend_sma

    valid = vol_percentile.notna() & trend_sma.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    vol_cheap_arr = vol_cheap.to_numpy()
    vol_expensive_arr = vol_expensive.to_numpy()
    uptrend_arr = uptrend.to_numpy()
    downtrend_arr = downtrend.to_numpy()
    valid_arr = valid.to_numpy()

    for i in range(n):
        if not in_position:
            if valid_arr[i] and vol_cheap_arr[i] and uptrend_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            exit_vol = valid_arr[i] and vol_expensive_arr[i]
            exit_trend = valid_arr[i] and downtrend_arr[i]
            exit_hold = bars_held >= hold_max
            if exit_vol or exit_trend or exit_hold:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits