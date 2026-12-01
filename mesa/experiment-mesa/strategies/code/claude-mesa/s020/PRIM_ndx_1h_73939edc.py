import numpy as np
import pandas as pd

PARAM_SPACE = {
    "drop_pct": (0.05, 1.5, "float"),
    "hold_bars": (3, 30, "int"),
    "target_pct": (0.2, 1.5, "float"),
}


def indicators(df, drop_pct, hold_bars, target_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    broker_hour = df.index.hour
    broker_day = df.index.normalize()

    hour_s = pd.Series(broker_hour, index=df.index)
    day_s = pd.Series(broker_day, index=df.index)

    # Precio de referencia: cierre de la barra de las 15:00 (ultimo precio
    # anterior al cruce de apertura de NY), propagado a lo largo de la
    # misma jornada de broker. No usa informacion futura: el valor de
    # las 15:00 ya existe cuando se evalua la barra de las 17:00.
    close_at_15 = close.where(hour_s == 15)
    pre_price = close_at_15.groupby(day_s).transform(
        lambda s: s.ffill()
    )
    pre_price = pre_price.where(hour_s >= 15)

    move_pct = (close / pre_price - 1.0) * 100.0

    rng = (high - low).replace(0.0, np.nan)
    third_level = low + rng / 3.0
    range_position = close - third_level

    out = pd.DataFrame(
        {
            "broker_hour": hour_s.astype(float),
            "pre_price": pre_price,
            "move_pct": move_pct,
            "range_position": range_position,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_pct, hold_bars, target_pct):
    close = df["close"]
    ind = indicators(df, drop_pct, hold_bars, target_pct)

    broker_hour = ind["broker_hour"].to_numpy()
    move_pct = ind["move_pct"].to_numpy()
    range_position = ind["range_position"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond = (
        (broker_hour == 17)
        & (move_pct <= -drop_pct)
        & (range_position > 0)
    )
    entry_cond = np.where(np.isnan(move_pct) | np.isnan(range_position), False, entry_cond)

    active = False
    pending_exit = False
    entry_price = np.nan
    entry_bar = -1

    close_vals = close.to_numpy()

    for i in range(n):
        hour = broker_hour[i]

        if active:
            if pending_exit:
                exits[i] = True
                active = False
                pending_exit = False
            else:
                bars_since = i - entry_bar
                target_hit = close_vals[i] >= entry_price * (1.0 + target_pct / 100.0)
                hold_hit = bars_since >= hold_bars
                if target_hit or hold_hit:
                    if hour != 0:
                        exits[i] = True
                        active = False
                    else:
                        pending_exit = True

        if (not active) and (not pending_exit) and hour != 0:
            if entry_cond[i]:
                entries[i] = True
                active = True
                entry_price = close_vals[i]
                entry_bar = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits