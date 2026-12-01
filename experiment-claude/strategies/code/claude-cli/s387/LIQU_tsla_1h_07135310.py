import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_gap": (0.3, 3.0, "float"),
    "vol_window": (20, 150, "int"),
    "hold_bars": (1, 6, "int"),
}


def _session_dates(df):
    # Clave de día de sesión, robusta a índice datetime con hora intradía.
    idx = df.index
    if hasattr(idx, "normalize"):
        return pd.Series(idx.normalize(), index=idx)
    return pd.Series(pd.to_datetime(idx).normalize(), index=idx)


def indicators(df, k_gap, vol_window, hold_bars):
    close = df["close"]
    open_ = df["open"]

    day_key = _session_dates(df)
    is_first_bar = (day_key != day_key.shift(1))
    is_first_bar.iloc[0] = True

    # Cierre de la ultima barra de la sesion anterior, mapeado a cada fila.
    daily_last_close = close.groupby(day_key).last()
    prev_day_close_by_day = daily_last_close.shift(1)
    prev_close = day_key.map(prev_day_close_by_day)

    # Volatilidad horaria causal (no usa el retorno de la barra actual).
    hourly_ret = close.pct_change()
    vol = hourly_ret.rolling(vol_window).std().shift(1)

    gap = open_ / prev_close - 1
    threshold = -k_gap * vol
    reabsorption = close - open_

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar
    out["prev_close"] = prev_close
    out["gap"] = gap
    out["vol"] = vol
    out["threshold"] = threshold
    out["reabsorption"] = reabsorption
    out["gap_condition"] = is_first_bar & (gap < threshold) & prev_close.notna() & vol.notna()
    out["reabsorption_condition"] = is_first_bar & (reabsorption > 0)
    out["trigger_on_first_bar"] = out["gap_condition"] & out["reabsorption_condition"]
    return out


def generate_signals(df, k_gap, vol_window, hold_bars):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, k_gap, vol_window, hold_bars)
    day_key = _session_dates(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    positions_by_day = {}
    for pos, key in enumerate(day_key.values):
        positions_by_day.setdefault(key, []).append(pos)

    trigger = ind["trigger_on_first_bar"].values
    prev_close_arr = ind["prev_close"].values
    close_arr = close.values

    for key, pos_list in positions_by_day.items():
        if len(pos_list) < 3:
            continue
        first_pos = pos_list[0]
        if not trigger[first_pos]:
            continue

        entry_pos = pos_list[1]
        target = prev_close_arr[first_pos]
        if np.isnan(target):
            continue

        entries.iat[entry_pos] = True

        last_pos_of_day = pos_list[-1]
        exit_pos = None
        bars_held = 0
        for pos in pos_list[2:]:
            bars_held += 1
            hit_target = close_arr[pos] >= target
            hit_hold = bars_held >= hold_bars
            is_last_of_session = pos == last_pos_of_day
            if hit_target or hit_hold or is_last_of_session:
                exit_pos = pos
                break

        if exit_pos is None:
            exit_pos = last_pos_of_day

        exits.iat[exit_pos] = True

    return entries, exits