import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_gap": (0.001, 0.02, "float"),
    "entry_offset": (1, 4, "int"),
    "hold_bars": (2, 10, "int"),
}


def _session_features(df):
    date_key = df.index.normalize()

    grp = df.groupby(date_key)
    session_open = grp["open"].transform("first")
    session_first_high = grp["high"].transform("first")
    bar_in_session = grp.cumcount()
    session_size = grp["close"].transform("size")

    daily_last_close = df["close"].groupby(date_key).last()
    prev_daily_close = daily_last_close.shift(1)
    prev_session_close = prev_daily_close.reindex(date_key)
    prev_session_close.index = df.index

    gap = session_open / prev_session_close - 1.0

    feats = pd.DataFrame(index=df.index)
    feats["session_open"] = session_open
    feats["session_first_high"] = session_first_high
    feats["prev_session_close"] = prev_session_close
    feats["gap"] = gap
    feats["bar_in_session"] = bar_in_session
    feats["session_size"] = session_size
    feats["close_vs_first_high"] = df["close"] - session_first_high
    return feats


def indicators(df, umbral_gap, entry_offset, hold_bars):
    feats = _session_features(df)
    out = pd.DataFrame(index=df.index)
    out["gap"] = feats["gap"]
    out["session_first_high"] = feats["session_first_high"]
    out["close_vs_first_high"] = feats["close_vs_first_high"]
    out["bar_in_session"] = feats["bar_in_session"]
    out["session_size"] = feats["session_size"]
    out["gap_threshold"] = -float(umbral_gap)
    out["is_entry_bar"] = (feats["bar_in_session"] == int(entry_offset)).astype(float)
    out["is_session_last_bar"] = (
        feats["bar_in_session"] == (feats["session_size"] - 1)
    ).astype(float)
    return out


def generate_signals(df, umbral_gap, entry_offset, hold_bars):
    feats = _session_features(df)

    gap = feats["gap"]
    bar_in_session = feats["bar_in_session"]
    session_size = feats["session_size"]
    session_first_high = feats["session_first_high"]

    is_entry_bar = bar_in_session == int(entry_offset)
    gap_bajista = gap < -float(umbral_gap)
    recuperacion = df["close"] > session_first_high

    entries = (is_entry_bar & gap_bajista & recuperacion).fillna(False)

    exit_session_end = (bar_in_session == (session_size - 1)).fillna(False)
    exit_hold = entries.shift(int(hold_bars), fill_value=False)

    exits = (exit_session_end | exit_hold).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits