import pandas as pd
import numpy as np

PARAM_SPACE = {
    "locoff_max": (0.10, 0.50, "float"),
    "locoff_min": (0.02, 0.15, "float"),
    "n_ref": (5, 40, "int"),
    "stop_atr": (2.0, 7.0, "float"),
}


def _atr14(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14, min_periods=14).mean()


def _day_level(df, n_ref):
    """Agrega por dia los tres bloques (00,04,08) que forman el tramo
    con el contado de EEUU cerrado. Todo queda cerrado al close del
    bloque de las 08:00 del propio dia, sin informacion futura."""
    idx = df.index
    day_key = pd.Series(idx.normalize(), index=idx)
    hour = pd.Series(idx.hour, index=idx)

    tmp = pd.DataFrame(
        {
            "day": day_key,
            "hour": hour,
            "high": df["high"],
            "low": df["low"],
            "close": df["close"],
            "volume": df["volume"],
        },
        index=idx,
    )

    off = tmp[tmp["hour"].isin([0, 4, 8])]
    day_agg = off.groupby("day").agg(H_off=("high", "max"), L_off=("low", "min"), V_off=("volume", "sum"))

    close08 = off[off["hour"] == 8].groupby("day")["close"].first()
    day_agg["close08"] = close08
    day_agg["weekday"] = pd.to_datetime(pd.Series(day_agg.index)).dt.weekday.to_numpy()

    rng = day_agg["H_off"] - day_agg["L_off"]
    loc_off = (day_agg["close08"] - day_agg["L_off"]) / rng
    loc_off = loc_off.where(rng != 0)
    day_agg["loc_off"] = loc_off

    non_monday = day_agg["weekday"] != 0
    nonmon = day_agg.loc[non_monday].sort_index().copy()
    nonmon["R_off"] = nonmon["V_off"].rolling(n_ref, min_periods=n_ref).median().shift(1)

    day_agg_sorted = day_agg.sort_index().reset_index().rename(columns={"index": "day"})
    nonmon_reset = nonmon.reset_index().rename(columns={"index": "day"})[["day", "R_off"]]
    merged = pd.merge_asof(day_agg_sorted, nonmon_reset, on="day", direction="backward")
    merged = merged.set_index("day")

    day_agg = day_agg.sort_index()
    day_agg["R_off"] = merged["R_off"]
    day_agg["ratio"] = day_agg["V_off"] / day_agg["R_off"]

    h12_time = dict(zip(tmp[tmp["hour"] == 12]["day"], tmp[tmp["hour"] == 12].index))
    h20_time = dict(zip(tmp[tmp["hour"] == 20]["day"], tmp[tmp["hour"] == 20].index))
    h08_time = dict(zip(tmp[tmp["hour"] == 8]["day"], tmp[tmp["hour"] == 8].index))

    return day_agg, day_key, hour, h12_time, h20_time, h08_time


def indicators(df, locoff_max, locoff_min, n_ref, stop_atr):
    idx = df.index
    atr14 = _atr14(df)
    day_agg, day_key, hour, h12_time, h20_time, h08_time = _day_level(df, n_ref)

    H_off_bar = pd.Series(np.nan, index=idx)
    L_off_bar = pd.Series(np.nan, index=idx)
    loc_off_bar = pd.Series(np.nan, index=idx)
    V_off_bar = pd.Series(np.nan, index=idx)
    R_off_bar = pd.Series(np.nan, index=idx)
    ratio_bar = pd.Series(np.nan, index=idx)

    hour8_mask = hour == 8
    if hour8_mask.any():
        days8 = day_key[hour8_mask]
        H_off_bar.loc[hour8_mask] = days8.map(day_agg["H_off"]).to_numpy()
        L_off_bar.loc[hour8_mask] = days8.map(day_agg["L_off"]).to_numpy()
        loc_off_bar.loc[hour8_mask] = days8.map(day_agg["loc_off"]).to_numpy()
        V_off_bar.loc[hour8_mask] = days8.map(day_agg["V_off"]).to_numpy()
        R_off_bar.loc[hour8_mask] = days8.map(day_agg["R_off"]).to_numpy()
        ratio_bar.loc[hour8_mask] = days8.map(day_agg["ratio"]).to_numpy()

    out = pd.DataFrame(
        {
            "atr14": atr14,
            "H_off": H_off_bar,
            "L_off": L_off_bar,
            "loc_off": loc_off_bar,
            "V_off": V_off_bar,
            "R_off": R_off_bar,
            "ratio_V_off": ratio_bar,
        },
        index=idx,
    )
    return out


def generate_signals(df, locoff_max, locoff_min, n_ref, stop_atr):
    idx = df.index
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    if locoff_max <= locoff_min:
        return entries, exits

    atr14 = _atr14(df)
    day_agg, day_key, hour, h12_time, h20_time, h08_time = _day_level(df, n_ref)

    open_price = df["open"]
    low_price = df["low"]

    date_list = list(day_agg.sort_index().index)
    date_pos = {d: i for i, d in enumerate(date_list)}

    position_open_until = None

    for d in date_list:
        if d not in day_agg.index:
            continue
        wd = day_agg.loc[d, "weekday"]
        if wd not in (1, 2, 3, 4):
            continue
        if d not in h12_time:
            continue

        entry_time = h12_time[d]
        if position_open_until is not None and entry_time <= position_open_until:
            continue

        loc_off_val = day_agg.loc[d, "loc_off"]
        V_off_val = day_agg.loc[d, "V_off"]
        R_off_val = day_agg.loc[d, "R_off"]

        if pd.isna(loc_off_val) or pd.isna(R_off_val) or R_off_val == 0:
            continue
        if not (locoff_min <= loc_off_val <= locoff_max):
            continue

        ratio = V_off_val / R_off_val
        if not (ratio <= 1.10):
            continue

        idx_d = date_pos[d]
        if idx_d + 2 >= len(date_list):
            continue
        d2 = date_list[idx_d + 2]
        if d2 not in h20_time:
            continue
        calendar_exit_time = h20_time[d2]

        if d not in h08_time:
            continue
        atr_val = atr14.loc[h08_time[d]]
        if pd.isna(atr_val):
            continue

        entry_price = open_price.loc[entry_time]
        stop_level = entry_price - stop_atr * atr_val

        window_mask = (idx >= entry_time) & (idx <= calendar_exit_time)
        window_idx = idx[window_mask]

        exit_time = calendar_exit_time
        for t in window_idx:
            if low_price.loc[t] <= stop_level:
                if t.hour == 0:
                    pos = idx.get_loc(t)
                    if pos + 1 < len(idx):
                        exit_time = idx[pos + 1]
                    else:
                        exit_time = t
                else:
                    exit_time = t
                break

        entries.loc[entry_time] = True
        exits.loc[exit_time] = True
        position_open_until = exit_time

    return entries, exits