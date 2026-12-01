import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min_pct": (0.2, 3.0, "float"),
    "gap_atr_n": (10, 60, "int"),
    "absorption_frac": (0.4, 0.9, "float"),
    "vol_mult": (0.5, 1.5, "float"),
    "close_gap_exit": (0, 1, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, gap_min_pct, gap_atr_n, absorption_frac, vol_mult, close_gap_exit):
    idx = df.index
    session = _session_id(idx)

    is_first_bar = session.ne(session.shift(1))
    is_first_bar.iloc[0] = True

    prev_close_series = df["close"].where(is_first_bar).ffill().shift(1)
    prev_close_of_day = prev_close_series.where(is_first_bar).ffill()

    gap_pct = (df["open"] / prev_close_of_day - 1.0) * 100.0

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / bar_range
    close_pos = close_pos.fillna(0.5)

    first_bar_gap = gap_pct.where(is_first_bar)
    first_bar_gap_ffill = first_bar_gap.ffill()

    first_bar_close_pos = close_pos.where(is_first_bar)
    first_bar_close_pos_ffill = first_bar_close_pos.ffill()

    first_bar_vol = df["volume"].where(is_first_bar)
    first_bar_vol_ffill = first_bar_vol.ffill()

    first_bar_vol_only = first_bar_vol.dropna()
    median_vol_only = first_bar_vol_only.rolling(
        window=gap_atr_n, min_periods=max(3, gap_atr_n // 3)
    ).median()
    median_vol_full = median_vol_only.reindex(first_bar_vol.index)
    median_vol_full.loc[first_bar_vol.notna()] = median_vol_only.values
    median_vol_ffill = median_vol_full.ffill().shift(1).ffill()

    is_second_bar = is_first_bar.shift(1).fillna(False) & (~is_first_bar)

    prev_close_of_day_for_second = prev_close_of_day

    out = pd.DataFrame(index=idx)
    out["gap_pct"] = gap_pct
    out["is_first_bar"] = is_first_bar
    out["is_second_bar"] = is_second_bar
    out["first_bar_gap_pct"] = first_bar_gap_ffill
    out["first_bar_close_pos"] = first_bar_close_pos_ffill
    out["first_bar_volume"] = first_bar_vol_ffill
    out["first_bar_vol_median"] = median_vol_ffill
    out["prev_close_of_day"] = prev_close_of_day_for_second
    out["close"] = df["close"]
    out["session"] = session
    return out


def generate_signals(df, gap_min_pct, gap_atr_n, absorption_frac, vol_mult, close_gap_exit):
    ind = indicators(df, gap_min_pct, gap_atr_n, absorption_frac, vol_mult, close_gap_exit)

    session = ind["session"]
    is_second_bar = ind["is_second_bar"]

    gap_condition = ind["first_bar_gap_pct"] < -gap_min_pct
    absorption_condition = ind["first_bar_close_pos"] > absorption_frac
    volume_condition = ind["first_bar_volume"] > (ind["first_bar_vol_median"] * vol_mult)

    entries = is_second_bar & gap_condition & absorption_condition & volume_condition
    entries = entries.fillna(False)

    is_last_bar_of_day = session.ne(session.shift(-1))
    is_last_bar_of_day.iloc[-1] = True

    gap_closed = False
    if close_gap_exit:
        gap_closed = ind["close"] >= ind["prev_close_of_day"]

    exits = is_last_bar_of_day | gap_closed
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits