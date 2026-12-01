import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "release_hour": (0, 23, "int"),
    "entry_lead_bars": (1, 5, "int"),
    "hold_bars": (1, 8, "int"),
    "vol_pct": (40, 100, "float"),
}


def indicators(df, release_hour, entry_lead_bars, hold_bars, vol_pct):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(24).std()
    vol_rank = realized_vol.rolling(250).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] if x.notna().sum() > 0 else np.nan,
        raw=False,
    )

    idx = df.index
    is_wednesday = idx.dayofweek == 2
    is_release_hour = idx.hour == release_hour
    is_release_bar = pd.Series(is_wednesday & is_release_hour, index=idx)

    out = pd.DataFrame(index=idx)
    out["realized_vol"] = realized_vol
    out["vol_rank_pct"] = vol_rank * 100.0
    out["is_release_bar"] = is_release_bar.astype(float)

    return out


def generate_signals(df, release_hour, entry_lead_bars, hold_bars, vol_pct):
    ind = indicators(df, release_hour, entry_lead_bars, hold_bars, vol_pct)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_release_bar = ind["is_release_bar"].astype(bool).to_numpy()
    vol_rank_pct = ind["vol_rank_pct"].to_numpy()

    release_positions = np.where(is_release_bar)[0]

    for pos in release_positions:
        entry_pos = pos - entry_lead_bars
        if entry_pos < 0:
            continue

        vr = vol_rank_pct[entry_pos]
        if np.isnan(vr) or vr >= vol_pct:
            continue

        exit_pos = pos + hold_bars
        if exit_pos >= n:
            continue

        entries.iloc[entry_pos] = True
        exits.iloc[exit_pos] = True

    return entries, exits