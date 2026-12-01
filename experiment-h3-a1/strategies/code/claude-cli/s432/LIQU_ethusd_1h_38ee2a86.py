import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 12, "int"),
    "weekend_drop_pct": (0.0, 5.0, "float"),
    "hold_bars": (3, 72, "int"),
}


def indicators(df, entry_hour, weekend_drop_pct, hold_bars):
    idx = df.index
    close = df["close"]

    # Último cierre conocido del viernes 21:00 UTC, propagado hacia adelante
    # (ffill solo usa información pasada, nunca futura).
    friday_mask = (idx.dayofweek == 4) & (idx.hour == 21)
    friday_close_raw = close.where(friday_mask)
    friday_close = friday_close_raw.ffill()

    # Cierre de la barra inmediatamente anterior a la actual.
    prev_close = close.shift(1)

    # Retorno del fin de semana medido hasta la barra anterior, en porcentaje.
    weekend_return_pct = (prev_close - friday_close) / friday_close * 100.0

    is_monday_entry_hour = pd.Series(
        (idx.dayofweek == 0) & (idx.hour == entry_hour), index=idx
    )

    out = pd.DataFrame(index=idx)
    out["friday_close"] = friday_close
    out["weekend_return_pct"] = weekend_return_pct
    out["is_monday_entry_hour"] = is_monday_entry_hour.astype(float)
    return out


def generate_signals(df, entry_hour, weekend_drop_pct, hold_bars):
    ind = indicators(df, entry_hour, weekend_drop_pct, hold_bars)
    close = df["close"]
    n = len(df)

    weekend_return_pct = ind["weekend_return_pct"].values
    friday_close = ind["friday_close"].values
    is_entry_hour = ind["is_monday_entry_hour"].values.astype(bool)
    close_vals = close.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    entry_friday_close = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            recovered = (not np.isnan(entry_friday_close)) and (
                close_vals[i] >= entry_friday_close
            )
            timed_out = bars_in_pos >= hold_bars
            if recovered or timed_out:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                entry_friday_close = np.nan
            continue

        if (
            is_entry_hour[i]
            and not np.isnan(weekend_return_pct[i])
            and not np.isnan(friday_close[i])
            and weekend_return_pct[i] < -weekend_drop_pct
        ):
            entries[i] = True
            in_position = True
            bars_in_pos = 0
            entry_friday_close = friday_close[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits