import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 120, "int"),
    "er_n": (10, 60, "int"),
    "er_min": (0.2, 0.6, "float"),
    "atr_n": (7, 28, "int"),
    "vol_cap": (0.6, 0.95, "float"),
}


def indicators(df, ma_n, er_n, er_min, atr_n, vol_cap):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    net_change = (close - close.shift(er_n)).abs()
    gross_change = (close - close.shift(1)).abs().rolling(er_n, min_periods=er_n).sum()
    er = net_change / gross_change.replace(0.0, np.nan)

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

    atr_pct = atr.rolling(250, min_periods=atr_n).quantile(vol_cap)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["er"] = er
    out["atr"] = atr
    out["atr_pct_cap"] = atr_pct
    return out


def generate_signals(df, ma_n, er_n, er_min, atr_n, vol_cap):
    close = df["close"]
    ind = indicators(df, ma_n, er_n, er_min, atr_n, vol_cap)

    ma = ind["ma"]
    er = ind["er"]
    atr = ind["atr"]
    atr_cap = ind["atr_pct_cap"]

    valid = ma.notna() & er.notna() & atr.notna() & atr_cap.notna()

    trend_up = close > ma
    efficient = er >= er_min
    vol_ok = atr < atr_cap

    entries = valid & trend_up & efficient & vol_ok

    trend_down = close < ma
    er_broken = er < (er_min / 2.0)

    # Stop por ATR calculado sobre el ATR vigente en el momento de la entrada.
    entry_price = close.where(entries).ffill()
    entry_atr = atr.where(entries).ffill()
    stop_hit = valid & entry_price.notna() & entry_atr.notna() & (
        close < (entry_price - 3.0 * entry_atr)
    )

    exits = valid & (trend_down | er_broken | stop_hit)
    exits = exits.fillna(False)
    entries = entries.fillna(False)

    return entries, exits