import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_len": (5, 30, "int"),
    "ret_thr": (0.5, 3.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "pos_thr": (0.05, 0.5, "float"),
    "hold_days": (1, 10, "int"),
}


def _session_markers(df):
    """Marca primera/última barra de cada sesión usando solo la hora del
    timestamp (hecho de calendario, no información futura de precio) y
    construye un id de día causal (cumsum desde la primera barra)."""
    hours = df.index.hour
    first_hour = hours.min()
    last_hour = hours.max()
    is_first_of_day = pd.Series(hours == first_hour, index=df.index)
    is_last_of_day = pd.Series(hours == last_hour, index=df.index)
    day_id = is_first_of_day.astype(int).cumsum() - 1
    return is_first_of_day, is_last_of_day, day_id


def indicators(df, vol_len, ret_thr, vol_mult, pos_thr, hold_days):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    vol_std = ret.rolling(vol_len, min_periods=vol_len).std()
    vol_avg = volume.rolling(vol_len, min_periods=vol_len).mean()
    bar_range = (high - low).replace(0.0, np.nan)
    pos_in_range = (close - low) / bar_range

    is_first_of_day, is_last_of_day, day_id = _session_markers(df)

    weak_bar = ret < (-ret_thr * vol_std)
    high_vol = volume > (vol_mult * vol_avg)
    low_close_pos = pos_in_range < pos_thr
    forced_unwind_score = (
        weak_bar.astype(float).fillna(0.0)
        + high_vol.astype(float).fillna(0.0)
        + low_close_pos.astype(float).fillna(0.0)
    )

    out = pd.DataFrame(
        {
            "ret": ret,
            "vol_std": vol_std,
            "vol_avg": vol_avg,
            "pos_in_range": pos_in_range,
            "is_first_of_day": is_first_of_day.astype(float),
            "is_last_of_day": is_last_of_day.astype(float),
            "day_id": day_id.astype(float),
            "forced_unwind_score": forced_unwind_score,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_len, ret_thr, vol_mult, pos_thr, hold_days):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    n = len(df)

    ret = close.pct_change()
    vol_std = ret.rolling(vol_len, min_periods=vol_len).std()
    vol_avg = volume.rolling(vol_len, min_periods=vol_len).mean()
    bar_range = (high - low).replace(0.0, np.nan)
    pos_in_range = (close - low) / bar_range

    is_first_of_day, is_last_of_day, day_id = _session_markers(df)

    weak_bar = ret < (-ret_thr * vol_std)
    high_vol = volume > (vol_mult * vol_avg)
    low_close_pos = pos_in_range < pos_thr

    signal_on_last_bar = (
        is_last_of_day
        & weak_bar.fillna(False)
        & high_vol.fillna(False)
        & low_close_pos.fillna(False)
    )

    # La entrada se ejecuta en la apertura de la primera barra del día
    # siguiente, que es la fila inmediatamente posterior a la última barra
    # de la sesión (shift(1) hacia atrás = causal, sin información futura).
    entries = signal_on_last_bar.shift(1, fill_value=False) & is_first_of_day
    entries = entries.fillna(False).astype(bool)

    # Mapeo día -> posición de su última barra, usando solo estructura de
    # calendario ya conocida (no precios futuros respecto de la decisión).
    positions = np.arange(n)
    last_mask = is_last_of_day.to_numpy()
    last_bar_positions = positions[last_mask]
    last_bar_day_ids = day_id.to_numpy()[last_mask]

    day_to_lastpos = pd.Series(last_bar_positions, index=last_bar_day_ids)
    day_to_lastpos = day_to_lastpos[~day_to_lastpos.index.duplicated(keep="last")]

    exits_arr = np.zeros(n, dtype=bool)
    entry_mask = entries.to_numpy()
    if entry_mask.any():
        entry_positions = positions[entry_mask]
        entry_day_ids = day_id.to_numpy()[entry_mask]
        target_days = entry_day_ids + hold_days
        mapped = day_to_lastpos.reindex(target_days)
        valid = mapped.notna().to_numpy()
        exit_positions = mapped.to_numpy()[valid].astype(int)
        exit_positions = exit_positions[(exit_positions >= 0) & (exit_positions < n)]
        if exit_positions.size > 0:
            exits_arr[exit_positions] = True

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits