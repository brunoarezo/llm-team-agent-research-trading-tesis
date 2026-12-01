import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hold_bars": (2, 12, "int"),
    "t": (0.5, 4.0, "float"),
    "atr_period": (10, 30, "int"),
}


def indicators(df, dia_entrada, hold_bars, t, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # retorno de la barra de cotización anterior (ya cerrada)
    bar_return = close.pct_change()
    prev_bar_return = bar_return.shift(1)

    dow = df.index.dayofweek
    is_target_dow = pd.Series(dow == dia_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_bar_return"] = prev_bar_return
    out["is_target_dow"] = is_target_dow
    return out


def generate_signals(df, dia_entrada, hold_bars, t, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, dia_entrada, hold_bars, t, atr_period)
    atr = ind["atr"]
    prev_bar_return = ind["prev_bar_return"]
    is_target_dow = ind["is_target_dow"]

    entry_cond = is_target_dow & (prev_bar_return < 0) & atr.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    atr_vals = atr.values
    entry_cond_vals = entry_cond.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            current_return = (close_vals[i] / entry_price) - 1.0
            atr_at_entry = atr_vals[entry_idx]
            hit_target = (
                not np.isnan(atr_at_entry)
                and entry_price != 0
                and current_return > t * (atr_at_entry / entry_price)
            )
            time_exit = bars_held >= hold_bars

            if hit_target or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                continue

        if not in_position and entry_cond_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]

    return entries, exits