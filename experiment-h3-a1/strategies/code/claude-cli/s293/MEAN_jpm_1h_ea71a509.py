import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_pct": (0.003, 0.03, "float"),
    "recover_frac": (0.1, 0.7, "float"),
    "vol_mult": (0.8, 2.5, "float"),
    "vol_lookback": (10, 40, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, gap_pct, recover_frac, vol_mult, vol_lookback):
    session = _session_id(df.index)
    is_first_bar = session.ne(session.shift(1))
    is_first_bar.iloc[0] = True

    prev_session_close = df["close"].shift(1)
    prev_session_close = prev_session_close.where(is_first_bar).ffill()

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)

    gap_ratio = df["open"] / prev_session_close
    recover_level = df["low"] + recover_frac * bar_range

    open_bar_volume = df["volume"].where(is_first_bar)
    avg_open_vol = open_bar_volume.ffill().shift(1).rolling(
        vol_lookback, min_periods=1
    ).mean()
    avg_open_vol = avg_open_vol.where(is_first_bar).ffill()

    vol_ratio = df["volume"] / avg_open_vol

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar
    out["prev_session_close"] = prev_session_close
    out["gap_ratio"] = gap_ratio
    out["recover_level"] = recover_level
    out["vol_ratio"] = vol_ratio
    out["open_bar_low"] = df["low"].where(is_first_bar).ffill()
    out["session_id"] = pd.Series(df.index.date, index=df.index)
    return out


def generate_signals(df, gap_pct, recover_frac, vol_mult, vol_lookback):
    ind = indicators(df, gap_pct, recover_frac, vol_mult, vol_lookback)

    session = pd.Series(df.index.date, index=df.index)
    is_first_bar = ind["is_first_bar"]
    is_second_bar = is_first_bar.shift(1).fillna(False) & (~is_first_bar)

    gap_down = ind["gap_ratio"] < (1 - gap_pct)
    absorption = df["close"] > ind["recover_level"]
    high_vol = ind["vol_ratio"] > vol_mult

    setup_on_open_bar = is_first_bar & gap_down & absorption & high_vol
    # propagate setup flag from the opening bar to the following bar of same session
    setup_flag = setup_on_open_bar.shift(1).fillna(False)

    entries = is_second_bar & setup_flag
    entries = entries.fillna(False)

    is_last_bar = session.ne(session.shift(-1))
    is_last_bar.iloc[-1] = True

    gap_closed = df["close"] >= ind["prev_session_close"]
    invalidation = df["close"] < ind["open_bar_low"]

    exits = (gap_closed | is_last_bar | invalidation) & (~is_first_bar)
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits