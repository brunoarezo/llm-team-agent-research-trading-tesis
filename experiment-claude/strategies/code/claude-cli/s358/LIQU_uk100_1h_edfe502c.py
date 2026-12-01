import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "r_umbral": (0.001, 0.010, "float"),
    "pos_umbral": (0.15, 0.55, "float"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, r_umbral, pos_umbral, hold_bars):
    idx = df.index
    date = pd.Series(idx.date, index=idx)
    weekday = pd.Series(idx.weekday, index=idx)

    grp = df.groupby(date)
    day_open = grp["open"].transform("first")
    day_high = grp["high"].transform("max")
    day_low = grp["low"].transform("min")
    day_close = grp["close"].transform("last")

    is_first_bar = (date != date.shift(1)).astype(int)

    # Tabla a nivel de día (un valor por día, agregados completos del día,
    # pero guardados en el timestamp de la PRIMERA barra de ese día).
    day_level = pd.DataFrame(
        {
            "day_open": day_open,
            "day_high": day_high,
            "day_low": day_low,
            "day_close": day_close,
            "weekday": weekday,
        },
        index=idx,
    )
    day_level_first = day_level[is_first_bar.astype(bool)]

    # Desplazamos un día completo hacia adelante: lo que sabíamos del día
    # ANTERIOR, disponible recién en la primera barra del día siguiente.
    prev = day_level_first.shift(1)
    prev = prev.reindex(idx)

    prev_day_open = prev["day_open"].ffill()
    prev_day_high = prev["day_high"].ffill()
    prev_day_low = prev["day_low"].ffill()
    prev_day_close = prev["day_close"].ffill()
    prev_weekday = prev["weekday"].ffill()

    friday_return = prev_day_close / prev_day_open - 1.0
    rng = prev_day_high - prev_day_low
    close_pos = (prev_day_close - prev_day_low) / rng.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["weekday"] = weekday.astype(float)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["prev_weekday"] = prev_weekday
    out["prev_day_high"] = prev_day_high
    out["friday_return"] = friday_return
    out["close_pos"] = close_pos
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, r_umbral, pos_umbral, hold_bars):
    ind = indicators(df, r_umbral, pos_umbral, hold_bars)
    n = len(df)

    weekday = ind["weekday"].to_numpy()
    is_first_bar = ind["is_first_bar"].to_numpy()
    prev_weekday = ind["prev_weekday"].to_numpy()
    friday_return = ind["friday_return"].to_numpy()
    close_pos = ind["close_pos"].to_numpy()
    prev_day_high = ind["prev_day_high"].to_numpy()
    high = df["high"].to_numpy()

    entry_mask = (
        (weekday == 0.0)
        & (is_first_bar == 1.0)
        & (prev_weekday == 4.0)
        & (friday_return < -r_umbral)
        & (close_pos < pos_umbral)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    friday_high_ref = np.nan

    for i in range(n):
        if not in_position and bool(entry_mask[i]):
            entries[i] = True
            in_position = True
            bars_in_pos = 0
            friday_high_ref = prev_day_high[i]
            continue

        if in_position:
            bars_in_pos += 1
            hit_high = (not math.isnan(friday_high_ref)) and (high[i] > friday_high_ref)
            if hit_high or bars_in_pos >= hold_bars:
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s