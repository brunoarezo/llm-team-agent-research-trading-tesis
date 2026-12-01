import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (0, 23, "int"),
    "sma_n": (10, 100, "int"),
    "vol_n": (5, 60, "int"),
    "vol_pct": (0.50, 0.95, "float"),
}


def indicators(df, hora_cierre, sma_n, vol_n, vol_pct):
    close = df["close"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    ret = close.pct_change()
    realized_vol = ret.rolling(vol_n, min_periods=vol_n).std()

    year_bars = 504
    min_periods_vol = max(vol_n * 3, 30)
    vol_threshold = realized_vol.rolling(
        year_bars, min_periods=min_periods_vol
    ).quantile(vol_pct)

    session_close_flag = pd.Series(
        (df.index.hour == hora_cierre).astype(int), index=df.index
    )

    out = pd.DataFrame(
        {
            "sma": sma,
            "realized_vol": realized_vol,
            "vol_threshold": vol_threshold,
            "session_close_flag": session_close_flag,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, sma_n, vol_n, vol_pct):
    ind = indicators(df, hora_cierre, sma_n, vol_n, vol_pct)
    close = df["close"]

    session_close_bar = df.index.hour == hora_cierre
    trend_ok = close > ind["sma"]
    vol_ok = ind["realized_vol"] <= ind["vol_threshold"]

    raw_entry = session_close_bar & trend_ok.fillna(False) & vol_ok.fillna(False)
    entries = raw_entry.fillna(False).astype(bool)

    exits = entries.shift(1).fillna(False).astype(bool)

    return entries, exits