import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (7, 28, "int"),
    "k_entrada": (0.5, 2.5, "float"),
    "media_len": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, atr_len, k_entrada, media_len, hold_bars):
    atr = _atr(df, atr_len)
    ret = (df["close"] - df["close"].shift(1)) / atr
    media = df["close"].rolling(media_len, min_periods=media_len).mean()
    hour = df.index.hour
    in_window = pd.Series(
        (hour >= 11) & (hour <= 14), index=df.index
    )
    above_media = df["close"] > media
    out = pd.DataFrame({
        "atr": atr,
        "ret": ret,
        "media": media,
        "in_window": in_window.astype(float),
        "above_media": above_media.astype(float),
    }, index=df.index)
    return out


def generate_signals(df, atr_len, k_entrada, media_len, hold_bars):
    ind = indicators(df, atr_len, k_entrada, media_len, hold_bars)
    ret = ind["ret"]
    in_window = ind["in_window"] > 0.5
    above_media = ind["above_media"] > 0.5

    entry_cond = (ret < -k_entrada) & in_window & above_media

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_vals = ind["atr"].values
    entry_cond_vals = entry_cond.values

    # mínimo de las dos barras previas a la entrada (stop estructural)
    prev_two_min = df["low"].rolling(2, min_periods=2).min().shift(1).values

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    stop_level = np.nan
    target_k = k_entrada * 0.75

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i] and not np.isnan(atr_vals[i]):
                in_position = True
                entry_idx = i
                entry_close = close[i]
                stop_level = prev_two_min[i]
                entries.iloc[i] = True
        else:
            bars_since = i - entry_idx
            cum_ret = (
                (close[i] - entry_close) / atr_vals[i]
                if atr_vals[i] and not np.isnan(atr_vals[i])
                else np.nan
            )

            cond_time = bars_since >= hold_bars
            cond_target = (not np.isnan(cum_ret)) and (cum_ret > target_k)
            cond_stop = (not np.isnan(stop_level)) and (close[i] < stop_level)

            if cond_time or cond_target or cond_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_close = np.nan
                stop_level = np.nan

    return entries, exits