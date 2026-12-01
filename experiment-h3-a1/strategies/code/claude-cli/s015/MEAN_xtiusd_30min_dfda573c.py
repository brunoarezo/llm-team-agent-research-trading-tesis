import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (50, 400, "int"),
    "s": (1.5, 4.0, "float"),
    "t": (0.5, 3.0, "float"),
    "b": (2, 6, "int"),
    "range_frac": (0.2, 0.5, "float"),
}

# Ventana horaria de la sesion americana (hora UTC del indice del dataframe)
SESSION_START_HOUR = 13
SESSION_END_HOUR = 20


def _session_mask(df):
    hours = df.index.hour
    return (hours >= SESSION_START_HOUR) & (hours < SESSION_END_HOUR)


def indicators(df, vol_window, s, t, b, range_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    vol = ret.rolling(vol_window, min_periods=vol_window).std()

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng

    session = pd.Series(_session_mask(df), index=df.index)
    entry_score = -ret / vol

    out = pd.DataFrame(
        {
            "return_30m": ret,
            "vol_30m": vol,
            "close_pos_range": close_pos,
            "entry_score": entry_score,
            "session_mask": session.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_window, s, t, b, range_frac):
    close = df["close"].to_numpy(dtype=float)
    open_ = df["open"].to_numpy(dtype=float)

    ind = indicators(df, vol_window, s, t, b, range_frac)
    ret = ind["return_30m"].to_numpy(dtype=float)
    vol = ind["vol_30m"].to_numpy(dtype=float)
    close_pos = ind["close_pos_range"].to_numpy(dtype=float)
    session = ind["session_mask"].to_numpy(dtype=float) > 0.5

    n = len(df)

    valid = (~np.isnan(ret)) & (~np.isnan(vol)) & (~np.isnan(close_pos)) & (vol > 0.0)
    signal_raw = np.zeros(n, dtype=bool)
    signal_raw[valid] = (
        (ret[valid] < -s * vol[valid])
        & (close_pos[valid] <= range_frac)
        & session[valid]
    )

    # La senal calculada sobre la barra cerrada i habilita la entrada en la
    # apertura de la barra i+1 (dato ya materializado, sin informacion futura).
    entry_flag = np.zeros(n, dtype=bool)
    entry_flag[1:] = signal_raw[:-1]

    ref_vol = np.full(n, np.nan)
    ref_vol[1:] = vol[:-1]

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_idx = -1
    trade_ref_vol = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx + 1
            move = (close[i] / entry_price) - 1.0
            recovered = (not np.isnan(trade_ref_vol)) and (move >= t * trade_ref_vol)
            if bars_held >= b or recovered:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1
                trade_ref_vol = np.nan
        else:
            if entry_flag[i] and not np.isnan(ref_vol[i]):
                entries[i] = True
                in_position = True
                entry_price = open_[i]
                entry_idx = i
                trade_ref_vol = ref_vol[i]

    entries_s = pd.Series(entries, index=df.index, dtype=bool)
    exits_s = pd.Series(exits, index=df.index, dtype=bool)
    return entries_s, exits_s