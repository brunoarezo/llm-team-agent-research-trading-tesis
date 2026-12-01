import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_slow": (120, 360, "int"),
    "n_look": (30, 100, "int"),
    "pb_min": (0.1, 0.8, "float"),
    "pb_max": (0.8, 2.5, "float"),
    "hold_max": (15, 60, "int"),
}


def indicators(df, n_slow, n_look, pb_min, pb_max, hold_max):
    close = df["close"]

    sma_slow = close.rolling(n_slow, min_periods=n_slow).mean()

    # Maximo de cierre de las n_look barras pasadas, SIN incluir la barra actual
    # (shift(1) antes del rolling evita mirar el cierre de la propia barra).
    roll_max_close = close.shift(1).rolling(n_look, min_periods=n_look).max()

    pullback_pct = (roll_max_close - close) / roll_max_close * 100.0

    structure_up = close > sma_slow
    shallow_pullback = (pullback_pct >= pb_min) & (pullback_pct <= pb_max)
    stopped_falling = close > df["low"].shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["roll_max_close"] = roll_max_close
    out["pullback_pct"] = pullback_pct
    out["structure_up"] = structure_up.astype(float)
    out["shallow_pullback"] = shallow_pullback.astype(float)
    out["stopped_falling"] = stopped_falling.astype(float)
    return out


def generate_signals(df, n_slow, n_look, pb_min, pb_max, hold_max):
    close = df["close"]
    low = df["low"]

    sma_slow = close.rolling(n_slow, min_periods=n_slow).mean()
    roll_max_close = close.shift(1).rolling(n_look, min_periods=n_look).max()
    pullback_pct = (roll_max_close - close) / roll_max_close * 100.0

    structure_up = close > sma_slow
    shallow_pullback = (pullback_pct >= pb_min) & (pullback_pct <= pb_max)
    stopped_falling = close > low.shift(1)

    valid = sma_slow.notna() & roll_max_close.notna()

    entries = structure_up & shallow_pullback & stopped_falling & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_level = np.nan

    close_vals = close.values
    structure_up_vals = structure_up.values
    roll_max_vals = roll_max_close.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            if close_vals[i] > target_level:
                exit_now = True
            elif not structure_up_vals[i]:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            target_level = roll_max_vals[i]

    entries = entries & (~exits)

    return entries, exits