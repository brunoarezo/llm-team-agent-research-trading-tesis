import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sem": (3, 20, "int"),        # nº de semanas-equivalentes para el rango
    "n_ret": (5, 60, "int"),        # barras para el retorno acumulado
    "hold_bars": (2, 20, "int"),    # barras a mantener tras la reapertura semanal
    "close_hour": (6, 23, "int"),   # hora UTC mínima para considerar "viernes tarde"
    "q_thresh": (0.15, 0.45, "float"),  # cuantil inferior del rango que define "extremo"
}

BARS_PER_DAY = 6            # velas de 4h por día
WEEK_BARS = BARS_PER_DAY * 5  # velas aproximadas por semana de mercado (lun-vie)


def indicators(df, n_sem, n_ret, hold_bars, close_hour, q_thresh):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    window = max(int(round(n_sem * WEEK_BARS)), 10)

    roll_high = high.rolling(window, min_periods=window).max()
    roll_low = low.rolling(window, min_periods=window).min()
    rng = roll_high - roll_low

    quartile_level = roll_low + rng * q_thresh
    median_level = roll_low + rng * 0.5

    ret_n = close.pct_change(n_ret)

    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)  # lunes=0 ... viernes=4

    is_late_friday = (dow == 4) & (hour >= close_hour)

    out = pd.DataFrame(index=df.index)
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["range"] = rng
    out["quartile_level"] = quartile_level
    out["median_level"] = median_level
    out["ret_n"] = ret_n
    out["is_late_friday"] = is_late_friday
    return out


def generate_signals(df, n_sem, n_ret, hold_bars, close_hour, q_thresh):
    ind = indicators(df, n_sem, n_ret, hold_bars, close_hour, q_thresh)
    close = df["close"]

    entry_condition = (
        ind["is_late_friday"]
        & (close <= ind["quartile_level"])
        & (ind["ret_n"] < 0)
        & ind["range"].notna()
        & ind["ret_n"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    median_vals = ind["median_level"].values
    cond_vals = entry_condition.values

    in_position = False
    entry_i = -1
    median_at_entry = np.nan

    for i in range(n):
        if not in_position:
            if cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                median_at_entry = median_vals[i]
        else:
            bars_since_entry = i - entry_i
            recovered = (not np.isnan(median_at_entry)) and (close_vals[i] >= median_at_entry)
            if bars_since_entry >= hold_bars or recovered:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                median_at_entry = np.nan

    return entries, exits