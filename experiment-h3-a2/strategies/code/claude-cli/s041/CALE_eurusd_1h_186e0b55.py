import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_fix": (14, 18, "int"),
    "k_dev": (0.2, 2.0, "float"),
    "atr_period": (5, 30, "int"),
    "hold_bars": (2, 12, "int"),
    "dias_obj": (0, 4, "int"),
}

def indicators(df, hora_fix, k_dev, atr_period, hold_bars, dias_obj):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    bar_return = close - open_

    is_fix_hour = (df.index.hour == hora_fix)

    dow_min = int(min(dias_obj, 4))
    dow_max = int(max(dias_obj, 0))
    # dias_obj se usa como límite superior del rango de días objetivo [0..dias_obj]
    is_target_dow = df.index.dayofweek <= dow_max

    fix_drop_magnitude = np.where(
        is_fix_hour & (bar_return < 0),
        (-bar_return) / atr.replace(0, np.nan),
        np.nan,
    )
    fix_drop_magnitude = pd.Series(fix_drop_magnitude, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["is_fix_hour"] = is_fix_hour
    out["is_target_dow"] = is_target_dow
    out["fix_drop_magnitude"] = fix_drop_magnitude
    out["fix_open_ref"] = np.where(is_fix_hour, open_, np.nan)
    return out


def generate_signals(df, hora_fix, k_dev, atr_period, hold_bars, dias_obj):
    ind = indicators(df, hora_fix, k_dev, atr_period, hold_bars, dias_obj)
    n = len(df)

    close = df["close"]

    trigger = (
        ind["is_fix_hour"]
        & ind["is_target_dow"]
        & (ind["fix_drop_magnitude"] > k_dev)
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(trigger.to_numpy())[0]
    entry_idx = entry_idx[entry_idx + 1 < n]
    entries.iloc[entry_idx + 1] = True

    fix_open_ref = ind["fix_open_ref"]

    active_entry_pos = -1
    active_deadline = -1
    active_ref_open = np.nan

    entry_positions = set((entry_idx + 1).tolist())

    close_vals = close.to_numpy()
    ref_vals = np.full(n, np.nan)
    # propagar el open de la barra de fixing que originó cada entrada
    fix_open_arr = fix_open_ref.to_numpy()
    last_fix_open = np.nan
    fix_open_at = np.full(n, np.nan)
    for i in range(n):
        if not np.isnan(fix_open_arr[i]):
            last_fix_open = fix_open_arr[i]
        fix_open_at[i] = last_fix_open

    in_position = False
    for i in range(n):
        if not in_position and i in entry_positions:
            in_position = True
            active_entry_pos = i
            active_deadline = min(i + hold_bars, n - 1)
            active_ref_open = fix_open_at[i - 1] if i - 1 >= 0 else np.nan

        if in_position:
            reverted = (not np.isnan(active_ref_open)) and (close_vals[i] >= active_ref_open)
            time_out = i >= active_deadline
            if reverted or time_out:
                exits.iloc[i] = True
                in_position = False

    return entries, exits