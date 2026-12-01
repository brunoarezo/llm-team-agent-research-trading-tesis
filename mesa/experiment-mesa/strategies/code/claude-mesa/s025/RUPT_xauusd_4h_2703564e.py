import numpy as np
import pandas as pd

PARAM_SPACE = {
    "comp_max": (0.6, 2.2, "float"),
    "buf_atr": (0.05, 0.5, "float"),
    "h_min": (4, 20, "int"),
    "hold": (1, 10, "int"),
}


def _daily_box_and_atr(df, comp_max, buf_atr):
    """Build per-bar continuous series for the Asia box (hours 0 & 4 broker
    time) and the trailing ATR30 computed strictly before the box, then
    broadcast the daily values across the bars of that same broker day.
    Nothing here uses information from bars later than the current bar
    relative to when that information becomes known."""
    idx = df.index
    hour = idx.hour.values
    day_key = idx.normalize()

    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    rng = pd.Series(high - low, index=idx)
    # Rolling average range of the 30 bars ending at (and including) the
    # current bar, then shifted by one bar so the value attached to a bar
    # reflects only bars strictly BEFORE it.
    rolling_atr = rng.rolling(30, min_periods=30).mean().shift(1)

    is_block = pd.Series(np.isin(hour, [0, 4]), index=idx)
    block_high_raw = pd.Series(high, index=idx).where(is_block)
    block_low_raw = pd.Series(low, index=idx).where(is_block)

    day_series = pd.Series(day_key, index=idx)
    techo = block_high_raw.groupby(day_series).transform("max")
    suelo = block_low_raw.groupby(day_series).transform("min")
    # Box is only fully known once the hour=4 bar has closed; hide it at
    # hour=0 (irrelevant anyway since no signal fires on hour 0 or 4).
    hour_is_zero = pd.Series(hour == 0, index=idx)
    techo = techo.where(~hour_is_zero)
    suelo = suelo.where(~hour_is_zero)

    # ATR30 is fixed as of the hour=0 bar of the day (using only prior
    # data) and then held constant (forward-filled) through the rest of
    # that broker day.
    atr_at_open = rolling_atr.where(hour == 0)
    atr30 = atr_at_open.groupby(day_series).ffill()

    amp = techo - suelo
    comp_ok = (amp <= comp_max * atr30).astype(float)
    entry_level = techo + buf_atr * atr30

    out = pd.DataFrame(
        {
            "amp": amp,
            "atr30": atr30,
            "techo": techo,
            "suelo": suelo,
            "entry_level": entry_level,
            "comp_ok": comp_ok,
        },
        index=idx,
    )
    return out, day_series


def indicators(df, comp_max, buf_atr, h_min, hold):
    ind, _ = _daily_box_and_atr(df, comp_max, buf_atr)
    return ind


def generate_signals(df, comp_max, buf_atr, h_min, hold):
    ind, day_series = _daily_box_and_atr(df, comp_max, buf_atr)

    idx = df.index
    n = len(idx)
    hour = idx.hour.values
    close = df["close"].to_numpy(dtype=float)

    techo = ind["techo"].to_numpy(dtype=float)
    suelo = ind["suelo"].to_numpy(dtype=float)
    entry_level = ind["entry_level"].to_numpy(dtype=float)
    comp_ok = ind["comp_ok"].to_numpy(dtype=float)
    day_codes = day_series.factorize()[0]

    allowed_hour = (hour >= h_min) & (hour <= 20) & (hour != 0) & (hour != 4)
    valid_ref = ~np.isnan(techo) & ~np.isnan(entry_level) & ~np.isnan(suelo)

    raw_entry = (
        allowed_hour
        & valid_ref
        & (comp_ok == 1.0)
        & (close >= entry_level)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    active_suelo = np.nan
    entered_days = set()
    pending_exit = False

    for i in range(n):
        if pending_exit:
            exits[i] = True
            in_position = False
            pending_exit = False
            continue

        if in_position:
            box_break = (not np.isnan(close[i])) and (close[i] < active_suelo)
            hold_done = (i - entry_i) >= hold
            if box_break or hold_done:
                if hour[i] == 0:
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
            continue

        if raw_entry[i] and day_codes[i] not in entered_days:
            entries[i] = True
            in_position = True
            entry_i = i
            active_suelo = suelo[i]
            entered_days.add(day_codes[i])

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s