import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dose": (0.5, 3.0, "float"),
    "vent": (20, 200, "int"),
    "obj": (0.05, 0.6, "float"),
    "hold": (1, 2, "int"),
}


def _session_frame(df):
    """Construye un marco diario con open/close en las horas 4/8/12/16 y
    los timestamps reales de cada una de esas barras."""
    idx = df.index
    day = idx.normalize()
    hour = idx.hour

    base = pd.DataFrame(
        {
            "day": day,
            "hour": hour,
            "open": df["open"].to_numpy(),
            "close": df["close"].to_numpy(),
        },
        index=idx,
    )
    ts = pd.Series(idx, index=idx)

    grouped_open = base.groupby(["day", "hour"])["open"].first().unstack("hour")
    grouped_close = base.groupby(["day", "hour"])["close"].first().unstack("hour")
    grouped_ts = ts.groupby([day, hour]).first().unstack(level=1)

    def col(frame, h):
        if h in frame.columns:
            return frame[h]
        return pd.Series(np.nan, index=frame.index)

    day_df = pd.DataFrame(index=grouped_open.index)
    day_df["open_h4"] = col(grouped_open, 4)
    day_df["close_h8"] = col(grouped_close, 8)
    day_df["close_h12"] = col(grouped_close, 12)
    day_df["close_h16"] = col(grouped_close, 16)
    day_df["ts_h8"] = col(grouped_ts, 8)
    day_df["ts_h12"] = col(grouped_ts, 12)
    day_df["ts_h16"] = col(grouped_ts, 16)

    return day_df.sort_index()


def _compute(df, dose, vent, obj):
    day_df = _session_frame(df)

    seg = day_df["close_h8"] / day_df["open_h4"] - 1.0
    abs_seg = seg.abs()
    sigma_seg = abs_seg.rolling(window=int(vent), min_periods=int(vent)).mean().shift(1)

    target_price = day_df["close_h8"] * (1.0 + obj * abs_seg)
    threshold = -dose * sigma_seg

    entry_cond = (seg <= threshold) & sigma_seg.notna() & seg.notna() & day_df["close_h8"].notna()

    day_df["seg"] = seg
    day_df["sigma_seg"] = sigma_seg
    day_df["threshold"] = threshold
    day_df["target_price"] = target_price
    day_df["entry_cond"] = entry_cond

    return day_df


def indicators(df, dose, vent, obj, hold):
    day_df = _compute(df, dose, vent, obj)

    out = pd.DataFrame(
        index=df.index,
        columns=["seg", "sigma_seg", "threshold", "target_price"],
        dtype=float,
    )

    valid_ts = day_df["ts_h8"].dropna()
    if len(valid_ts) > 0:
        positions = pd.DatetimeIndex(valid_ts.to_numpy())
        out.loc[positions, "seg"] = day_df.loc[valid_ts.index, "seg"].to_numpy()
        out.loc[positions, "sigma_seg"] = day_df.loc[valid_ts.index, "sigma_seg"].to_numpy()
        out.loc[positions, "threshold"] = day_df.loc[valid_ts.index, "threshold"].to_numpy()
        out.loc[positions, "target_price"] = day_df.loc[valid_ts.index, "target_price"].to_numpy()

    return out


def generate_signals(df, dose, vent, obj, hold):
    day_df = _compute(df, dose, vent, obj)
    hold = int(hold)

    hit_h12 = day_df["close_h12"] >= day_df["target_price"]

    if hold == 1:
        exit_ts = day_df["ts_h12"]
    else:
        exit_ts = day_df["ts_h12"].where(hit_h12, day_df["ts_h16"])

    valid_entry = (
        day_df["entry_cond"]
        & day_df["ts_h8"].notna()
        & exit_ts.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_ts_list = day_df.loc[valid_entry, "ts_h8"].dropna()
    exit_ts_list = exit_ts.loc[valid_entry].dropna()

    if len(entry_ts_list) > 0:
        entries.loc[pd.DatetimeIndex(entry_ts_list.to_numpy())] = True

    if len(exit_ts_list) > 0:
        exits.loc[pd.DatetimeIndex(exit_ts_list.to_numpy())] = True

    return entries, exits