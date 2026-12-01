import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "dia_salida": (0, 4, "int"),
    "hold_bars": (4, 20, "int"),
    "umbral_semana": (-0.04, 0.04, "float"),
}


def indicators(df, dia_entrada, dia_salida, hold_bars, umbral_semana):
    dayofweek = pd.Series(df.index.dayofweek, index=df.index).astype(float)

    date_norm = pd.Series(df.index.normalize(), index=df.index)
    is_first_bar_of_day = (date_norm != date_norm.shift(1))
    is_first_bar_of_day.iloc[0] = True
    is_first_bar_of_day = is_first_bar_of_day.astype(float)

    week_period = pd.Series(df.index.to_period("W-FRI"), index=df.index)
    weekly_last_close = df["close"].groupby(week_period).last()
    weekly_ret = weekly_last_close.pct_change()
    prev_week_ret = weekly_ret.shift(1)
    prev_week_ret_aligned = week_period.map(prev_week_ret).astype(float)

    out = pd.DataFrame(index=df.index)
    out["dayofweek"] = dayofweek
    out["is_first_bar_of_day"] = is_first_bar_of_day
    out["prev_week_ret"] = prev_week_ret_aligned
    return out


def generate_signals(df, dia_entrada, dia_salida, hold_bars, umbral_semana):
    ind = indicators(df, dia_entrada, dia_salida, hold_bars, umbral_semana)
    dayofweek = ind["dayofweek"]
    is_first_bar_of_day = ind["is_first_bar_of_day"] > 0.5
    prev_week_ret = ind["prev_week_ret"]

    entries = (
        (dayofweek == dia_entrada)
        & is_first_bar_of_day
        & (prev_week_ret < umbral_semana)
    )

    n = len(df)
    hold_bars_int = int(hold_bars)
    entry_positions = np.flatnonzero(entries.to_numpy())

    exit_by_hold = np.zeros(n, dtype=bool)
    for pos in entry_positions:
        target = pos + hold_bars_int
        if target < n:
            exit_by_hold[target] = True
        else:
            exit_by_hold[n - 1] = True

    exit_by_day = (dayofweek == dia_salida).to_numpy()

    exits = pd.Series(exit_by_hold | exit_by_day, index=df.index)

    return entries, exits