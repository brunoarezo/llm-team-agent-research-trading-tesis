import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d": (15, 100, "int"),
    "f": (0.3, 0.8, "float"),
    "g": (15, 100, "int"),
    "h": (2, 8, "int"),
}


def indicators(df, d, f, g, h):
    hour = df.index.hour

    # Referencia: close de la primera hora completa de contado (hora 17 del broker)
    anchor_mask = (hour == 17)
    anchor_close = df["close"].where(anchor_mask)
    anchor_close = anchor_close.groupby(df.index.date).transform(
        lambda s: s.ffill()
    )

    # Umbral de concesión respecto al ancla
    drop_threshold = anchor_close * (1 - d / 10000.0)
    concession_pct = (df["close"] - anchor_close) / anchor_close * 10000.0

    # Filtro de fuerza en la propia barra (cierre en parte alta del rango)
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_position = (df["close"] - df["low"]) / rng
    close_position = close_position.fillna(0.0)

    out = pd.DataFrame(index=df.index)
    out["anchor_close"] = anchor_close
    out["drop_threshold"] = drop_threshold
    out["concession_pct"] = concession_pct
    out["close_position"] = close_position
    return out


def generate_signals(df, d, f, g, h):
    ind = indicators(df, d, f, g, h)
    hour = df.index.hour
    dates = pd.Series(df.index.date, index=df.index)

    body_hours = hour.isin([18, 19, 20, 21])
    has_anchor = ind["anchor_close"].notna()

    cond_drop = df["close"] <= ind["drop_threshold"]
    cond_strength = ind["close_position"] >= f

    raw_signal = body_hours & has_anchor & cond_drop & cond_strength

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = 0.0
    bars_since_entry = 0
    entered_today = {}

    close = df["close"].values
    sig = raw_signal.values
    day_arr = dates.values
    hour_arr = hour.values

    target_mult = 1 + g / 10000.0

    pending_exit = False

    for i in range(n):
        day = day_arr[i]

        if in_position:
            bars_since_entry += 1
            hit_target = close[i] >= entry_price * target_mult
            hit_timeout = bars_since_entry >= h

            if pending_exit:
                # salida diferida porque la barra anterior de señal era 00:00
                if hour_arr[i] != 0:
                    exits.iloc[i] = True
                    in_position = False
                    pending_exit = False
                    continue
                else:
                    continue

            if hit_target or hit_timeout:
                if hour_arr[i] == 0:
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
        else:
            if sig[i] and not entered_today.get(day, False):
                entries.iloc[i] = True
                in_position = True
                entry_price = close[i]
                bars_since_entry = 0
                entered_today[day] = True

    return entries, exits