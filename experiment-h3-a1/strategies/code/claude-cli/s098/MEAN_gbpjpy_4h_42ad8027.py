import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_range": (15, 45, "int"),
    "m_trend": (30, 70, "int"),
    "k_atr": (0.3, 2.0, "float"),
    "exit_ma": (10, 30, "int"),
    "hold_max": (6, 20, "int"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def indicators(df, n_range, m_trend, k_atr, exit_ma, hold_max):
    close = df["close"]

    rolling_min_n = close.rolling(n_range).min()
    sma_m = close.rolling(m_trend).mean()
    atr14 = _atr(df, 14)
    lower_band = sma_m - k_atr * atr14

    sma_exit = close.rolling(exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["rolling_min_n"] = rolling_min_n
    out["sma_m"] = sma_m
    out["atr14"] = atr14
    out["lower_band"] = lower_band
    out["sma_exit"] = sma_exit
    out["is_range_low"] = (close <= rolling_min_n).astype(int)
    out["below_band"] = (close < lower_band).astype(int)
    return out


def generate_signals(df, n_range, m_trend, k_atr, exit_ma, hold_max):
    close = df["close"]

    rolling_min_n = close.rolling(n_range).min()
    sma_m = close.rolling(m_trend).mean()
    atr14 = _atr(df, 14)
    lower_band = sma_m - k_atr * atr14
    sma_exit = close.rolling(exit_ma).mean()

    is_range_low = close <= rolling_min_n
    below_band = close < lower_band

    entries_raw = (is_range_low & below_band).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    close_vals = close.values
    sma_exit_vals = sma_exit.values
    atr_vals = atr14.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            c = close_vals[i]
            sma_e = sma_exit_vals[i]

            hit_trend_exit = (not np.isnan(sma_e)) and (c > sma_e)
            hit_time_exit = bars_in_trade >= hold_max
            hit_stop = (not np.isnan(entry_atr)) and (c < entry_price - 2.0 * entry_atr)

            if hit_trend_exit or hit_time_exit or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0

    return entries, exits