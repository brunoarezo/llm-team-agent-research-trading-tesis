import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_len": (10, 80, "int"),
    "slow_len": (100, 320, "int"),
    "vol_len": (12, 120, "int"),
    "vol_low": (0.05, 0.35, "float"),
    "vol_high": (0.7, 0.97, "float"),
}


def indicators(df, fast_len, slow_len, vol_len, vol_low, vol_high):
    close = df["close"]

    ema_fast = close.ewm(span=fast_len, adjust=False).mean()
    ema_slow = close.ewm(span=slow_len, adjust=False).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_len, min_periods=vol_len).std()

    roll_window = 1000
    vol_pct_low = realized_vol.rolling(window=roll_window, min_periods=vol_len).quantile(vol_low)
    vol_pct_high = realized_vol.rolling(window=roll_window, min_periods=vol_len).quantile(vol_high)

    out = pd.DataFrame(
        {
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "realized_vol": realized_vol,
            "vol_pct_low": vol_pct_low,
            "vol_pct_high": vol_pct_high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast_len, slow_len, vol_len, vol_low, vol_high):
    ind = indicators(df, fast_len, slow_len, vol_len, vol_low, vol_high)
    close = df["close"]

    ema_fast = ind["ema_fast"]
    ema_slow = ind["ema_slow"]
    realized_vol = ind["realized_vol"]
    vol_pct_low = ind["vol_pct_low"]
    vol_pct_high = ind["vol_pct_high"]

    trend_up = (ema_fast > ema_slow) & (close > ema_slow)
    in_vol_band = (realized_vol >= vol_pct_low) & (realized_vol <= vol_pct_high)

    valid = ema_fast.notna() & ema_slow.notna() & realized_vol.notna() & vol_pct_low.notna() & vol_pct_high.notna()

    entries = trend_up & in_vol_band & valid

    trend_down = ema_fast < ema_slow
    vol_shock = realized_vol > vol_pct_high
    exits = (trend_down | vol_shock) & valid

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits