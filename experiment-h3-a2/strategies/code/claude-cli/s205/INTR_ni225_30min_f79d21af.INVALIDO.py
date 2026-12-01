import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.0, 0.01, "float"),
    "umbral_pos": (0.5, 0.9, "float"),
    "hold_bars": (1, 6, "int"),
}

MORNING_START_MIN = 9 * 60
MORNING_END_MIN = 11 * 60 + 30
AFTERNOON_START_MIN = 12 * 60 + 30
AFTERNOON_END_MIN = 15 * 60


def _session_features(df):
    idx = df.index
    minutes = idx.hour * 60 + idx.minute
    date = idx.normalize()

    morning_mask = (minutes >= MORNING_START_MIN) & (minutes < MORNING_END_MIN)
    afternoon_mask = (minutes >= AFTERNOON_START_MIN) & (minutes < AFTERNOON_END_MIN)
    entry_mask = minutes == AFTERNOON_START_MIN

    morning_open = df["open"].where(morning_mask)
    morning_close = df["close"].where(morning_mask)
    morning_high = df["high"].where(morning_mask)
    morning_low = df["low"].where(morning_mask)

    g_open = morning_open.groupby(date).transform("first")
    g_close = morning_close.groupby(date).transform("last")
    g_high = morning_high.groupby(date).transform("max")
    g_low = morning_low.groupby(date).transform("min")

    morning_ret = g_close / g_open - 1.0
    morning_range = g_high - g_low
    safe_range = morning_range.where(morning_range > 0)
    morning_close_pos = (g_close - g_low) / safe_range

    bars_since_open = pd.Series(np.nan, index=idx)
    if afternoon_mask.any():
        cumcount = df.loc[afternoon_mask].groupby(date[afternoon_mask]).cumcount()
        bars_since_open.loc[afternoon_mask] = cumcount.astype(float)

    last_bar_of_day = pd.Series(np.nan, index=idx)
    if afternoon_mask.any():
        group_size = (
            df.loc[afternoon_mask]["close"]
            .groupby(date[afternoon_mask])
            .transform("size")
        )
        last_bar_of_day.loc[afternoon_mask] = (group_size - 1).astype(float)

    return (
        morning_ret,
        morning_close_pos,
        bars_since_open,
        last_bar_of_day,
        entry_mask,
        afternoon_mask,
    )


def indicators(df, umbral_ret, umbral_pos, hold_bars):
    (
        morning_ret,
        morning_close_pos,
        bars_since_open,
        last_bar_of_day,
        entry_mask,
        afternoon_mask,
    ) = _session_features(df)

    out = pd.DataFrame(index=df.index)
    out["morning_ret"] = morning_ret
    out["morning_close_pos"] = morning_close_pos
    out["bars_since_open"] = bars_since_open
    out["last_bar_of_day"] = last_bar_of_day
    out["entry_bar"] = entry_mask.astype(bool)
    out["afternoon_bar"] = afternoon_mask.astype(bool)
    return out


def generate_signals(df, umbral_ret, umbral_pos, hold_bars):
    (
        morning_ret,
        morning_close_pos,
        bars_since_open,
        last_bar_of_day,
        entry_mask,
        afternoon_mask,
    ) = _session_features(df)

    entry_condition = (
        entry_mask
        & (morning_ret > umbral_ret)
        & (morning_close_pos >= umbral_pos)
    )

    exit_condition = afternoon_mask & (
        (bars_since_open == hold_bars) | (bars_since_open == last_bar_of_day)
    )

    entries = entry_condition.fillna(False).astype(bool)
    exits = exit_condition.fillna(False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits