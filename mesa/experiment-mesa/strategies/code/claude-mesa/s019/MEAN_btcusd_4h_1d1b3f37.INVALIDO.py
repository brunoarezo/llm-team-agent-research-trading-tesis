import numpy as np
import pandas as pd

PARAM_SPACE = {
    "dose": (0.6, 2.0, "float"),
    "vent": (80, 320, "int"),
    "obj": (0.05, 0.35, "float"),
    "hold": (1, 6, "int"),
}


def _operable_masks(df):
    hours = df.index.hour
    is_h4 = (hours == 4)
    is_h8 = (hours == 8)
    operable = np.isin(hours, [4, 8, 12, 16])
    return is_h4, is_h8, operable


def _day_series(df, mask, col):
    idx = pd.to_datetime(pd.Index(df.index[mask].date))
    vals = df.loc[mask, col].to_numpy()
    s = pd.Series(vals, index=idx)
    s = s.groupby(level=0).first()
    return s.sort_index()


def _day_stats(df, vent):
    is_h4, is_h8, operable = _operable_masks(df)

    open4 = _day_series(df, is_h4, "open")
    close8 = _day_series(df, is_h8, "close")

    day_df = pd.concat({"open4": open4, "close8": close8}, axis=1)
    day_df["seg"] = day_df["close8"] / day_df["open4"] - 1.0
    day_df["abs_seg"] = day_df["seg"].abs()
    # sigma_seg usa solo sesiones PASADAS (shift(1) excluye la sesion actual)
    day_df["sigma_seg"] = (
        day_df["abs_seg"].shift(1).rolling(int(vent), min_periods=int(vent)).mean()
    )

    day_key_full = pd.to_datetime(pd.Index(df.index.date))
    seg_map = day_df["seg"].reindex(day_key_full).to_numpy()
    abs_seg_map = day_df["abs_seg"].reindex(day_key_full).to_numpy()
    sigma_map = day_df["sigma_seg"].reindex(day_key_full).to_numpy()

    return is_h8, operable, seg_map, abs_seg_map, sigma_map


def indicators(df, dose, vent, obj, hold):
    is_h8, operable, seg_map, abs_seg_map, sigma_map = _day_stats(df, vent)

    with np.errstate(invalid="ignore"):
        threshold_map = -float(dose) * sigma_map
        cond_map = seg_map <= threshold_map

    cond_map = np.where(np.isnan(sigma_map), False, cond_map)

    out = pd.DataFrame(index=df.index)
    out["seg"] = seg_map
    out["abs_seg"] = abs_seg_map
    out["sigma_seg"] = sigma_map
    out["threshold"] = threshold_map
    out["entry_cond_raw"] = cond_map.astype(float)
    out["operable"] = operable.astype(float)
    return out


def generate_signals(df, dose, vent, obj, hold):
    n = len(df)
    is_h8, operable, seg_map, abs_seg_map, sigma_map = _day_stats(df, vent)

    with np.errstate(invalid="ignore"):
        cond_map = seg_map <= (-float(dose) * sigma_map)
    cond_map = np.where(np.isnan(sigma_map), False, cond_map)

    rank = np.cumsum(operable.astype(int)) - 1

    close_vals = df["close"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    deadline_rank = -1
    target = np.nan
    hold_i = int(hold)

    for i in range(n):
        if in_position and operable[i]:
            r = rank[i]
            if close_vals[i] >= target:
                exits_arr[i] = True
                in_position = False
            elif r >= deadline_rank:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and is_h8[i] and bool(cond_map[i]):
            entries_arr[i] = True
            in_position = True
            entry_price = close_vals[i]
            target = entry_price * (1.0 + float(obj) * abs_seg_map[i])
            deadline_rank = rank[i] + hold_i

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits