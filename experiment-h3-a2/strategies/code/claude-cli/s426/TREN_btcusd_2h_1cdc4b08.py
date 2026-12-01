import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ema_rapida": (8, 50, "int"),
    "ema_lenta": (55, 200, "int"),
    "vol_ventana": (12, 96, "int"),
    "vol_pct": (40, 90, "float"),
    "hold_max": (12, 200, "int"),
}


def indicators(df, ema_rapida, ema_lenta, vol_ventana, vol_pct, hold_max):
    close = df["close"]

    ema_fast = close.ewm(span=ema_rapida, adjust=False).mean()
    ema_slow = close.ewm(span=ema_lenta, adjust=False).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_ventana).std()

    min_p = max(vol_ventana * 2, 30)

    def _pct_rank(window):
        w = window.dropna()
        if len(w) < 2 or np.isnan(window.iloc[-1]):
            return np.nan
        last = window.iloc[-1]
        return (w <= last).sum() / len(w) * 100.0

    vol_percentile = realized_vol.rolling(window=500, min_periods=min_p).apply(
        _pct_rank, raw=False
    )

    out = pd.DataFrame(
        {
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "realized_vol": realized_vol,
            "vol_percentile": vol_percentile,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ema_rapida, ema_lenta, vol_ventana, vol_pct, hold_max):
    ind = indicators(df, ema_rapida, ema_lenta, vol_ventana, vol_pct, hold_max)

    close = df["close"]
    ema_fast = ind["ema_fast"]
    ema_slow = ind["ema_slow"]
    vol_percentile = ind["vol_percentile"]

    trend_ok = (close > ema_slow) & (ema_fast > ema_slow)
    vol_ok_entry = vol_percentile < vol_pct
    vol_tense = vol_percentile > (100 - vol_pct / 2.0)

    cross_below = (close < ema_fast) & (close.shift(1) >= ema_fast.shift(1))

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    valid = trend_ok.notna() & vol_ok_entry.notna() & vol_tense.notna() & cross_below.notna()

    for i in range(len(df)):
        if not valid.iloc[i] and not in_position:
            continue

        if in_position:
            bars_in_pos += 1
            exit_cond = (
                bool(cross_below.iloc[i])
                or bool(vol_tense.iloc[i])
                or (bars_in_pos >= hold_max)
            )
            if exit_cond:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if bool(trend_ok.iloc[i]) and bool(vol_ok_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0

    return entries, exits