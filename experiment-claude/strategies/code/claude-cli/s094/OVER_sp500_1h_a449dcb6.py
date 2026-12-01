import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_cierre": (14, 21, "int"),
    "gap_horas": (10, 18, "int"),
    "vol_n": (10, 40, "int"),
    "vol_max": (1.2, 3.0, "float"),
    "trend_n": (20, 100, "int"),
}


def indicators(df, hora_cierre, gap_horas, vol_n, vol_max, trend_n):
    close = df["close"]

    ret = np.log(close / close.shift(1))
    realized_vol = ret.rolling(vol_n, min_periods=vol_n).std()
    vol_median = realized_vol.rolling(vol_n * 3, min_periods=vol_n * 3).median()
    vol_ratio = realized_vol / vol_median

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()
    above_trend = close > trend_ma

    hour = df.index.hour
    is_close_bar = pd.Series(hour == hora_cierre, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["trend_ma"] = trend_ma
    out["above_trend"] = above_trend.astype(float)
    out["is_close_bar"] = is_close_bar.astype(float)
    return out


def generate_signals(df, hora_cierre, gap_horas, vol_n, vol_max, trend_n):
    ind = indicators(df, hora_cierre, gap_horas, vol_n, vol_max, trend_n)

    no_estres = ind["vol_ratio"] <= vol_max
    above_trend = ind["above_trend"] > 0.5
    is_close_bar = ind["is_close_bar"] > 0.5

    valid = ind["vol_ratio"].notna() & ind["trend_ma"].notna()

    entries = is_close_bar & no_estres & above_trend & valid
    entries = entries.fillna(False)

    hold_max = int(round((gap_horas + 6)))

    n = len(df)
    exits = pd.Series(False, index=df.index)
    idx = df.index
    hour = idx.hour

    entry_positions = np.flatnonzero(entries.values)
    reopen_threshold = hora_cierre  # reapertura: primera barra cuyo hour supera hora_cierre tras cruzar el gap

    for pos in entry_positions:
        entry_time = idx[pos]
        target_time = entry_time + pd.Timedelta(hours=gap_horas)
        limit = min(pos + hold_max, n - 1)
        exit_pos = None
        for j in range(pos + 1, limit + 1):
            if idx[j] > target_time:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits