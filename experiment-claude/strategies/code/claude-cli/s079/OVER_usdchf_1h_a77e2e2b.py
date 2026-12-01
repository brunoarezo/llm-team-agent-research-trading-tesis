import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "vol_n": (5, 60, "int"),
    "pct_vol": (0.05, 0.95, "float"),
    "hold_bars": (0, 24, "int"),
}

_GAP_HOURS = 20          # umbral fijo (H1) para detectar el cierre de fin de semana
_RANK_WINDOW = 24 * 60   # ventana base (~60 dias de barras horarias) para el percentil de vol


def indicators(df, hora_entrada, vol_n, pct_vol, hold_bars):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n).std()

    rank_window = max(_RANK_WINDOW, vol_n * 10)
    vol_rank = realized_vol.rolling(rank_window, min_periods=vol_n).rank(pct=True)

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    time_gap = df.index.to_series().diff()
    reopen_flag = (time_gap > pd.Timedelta(hours=_GAP_HOURS)).astype(float)

    friday_entry_flag = ((weekday == 4) & (hour == hora_entrada)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["reopen_flag"] = reopen_flag
    out["friday_entry_flag"] = friday_entry_flag
    return out


def generate_signals(df, hora_entrada, vol_n, pct_vol, hold_bars):
    ind = indicators(df, hora_entrada, vol_n, pct_vol, hold_bars)

    vol_ok = (ind["vol_rank"] <= pct_vol).fillna(False)
    friday_entry_mask = ind["friday_entry_flag"] > 0.5

    entries = (friday_entry_mask & vol_ok).astype(bool)

    reopen_mask = (ind["reopen_flag"] > 0.5)
    exits = reopen_mask.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits