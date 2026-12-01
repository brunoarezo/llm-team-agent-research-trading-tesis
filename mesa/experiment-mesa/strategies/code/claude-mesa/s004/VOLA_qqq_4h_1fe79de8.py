import pandas as pd
import numpy as np

PARAM_SPACE = {
    "open_rng_mult": (0.4, 2.0, "float"),
    "close_frac": (0.2, 0.9, "float"),
    "exp_mult": (1.0, 3.5, "float"),
    "hold_max": (2, 10, "int"),
}


def indicators(df, open_rng_mult, close_frac, exp_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de cada barra y mediana causal de las ultimas 50 barras
    # (shift(1) para que la barra actual nunca entre en su propio umbral).
    rng = high - low
    med_rng = rng.rolling(50).median().shift(1)

    hour = pd.Series(df.index.hour, index=df.index)
    session = pd.Series(df.index.date, index=df.index)

    is_h12 = hour == 12
    is_h16 = hour == 16

    # Valores de la barra de hora 12, propagados hacia adelante SOLO dentro
    # de la misma sesion (ffill en orden temporal, nunca hacia atras).
    h12_rng_raw = rng.where(is_h12)
    h12_high_raw = high.where(is_h12)
    h12_med_raw = med_rng.where(is_h12)

    h12_rng_session = h12_rng_raw.groupby(session).ffill()
    h12_high_session = h12_high_raw.groupby(session).ffill()
    h12_med_session = h12_med_raw.groupby(session).ffill()

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["med_rng"] = med_rng
    out["h12_rng_session"] = h12_rng_session
    out["h12_high_session"] = h12_high_session
    out["h12_med_session"] = h12_med_session
    out["close_pos"] = close_pos
    out["is_h16"] = is_h16
    return out


def generate_signals(df, open_rng_mult, close_frac, exp_mult, hold_max):
    ind = indicators(df, open_rng_mult, close_frac, exp_mult, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    high = df["high"].to_numpy()

    rng = ind["rng"].to_numpy()
    med_rng = ind["med_rng"].to_numpy()
    h12_rng = ind["h12_rng_session"].to_numpy()
    h12_high = ind["h12_high_session"].to_numpy()
    h12_med = ind["h12_med_session"].to_numpy()
    is_h16 = ind["is_h16"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = np.nan
    entry_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1

            stop_hit = close[i] < stop_level

            target_hit = (
                not np.isnan(med_rng[i])
                and rng[i] >= exp_mult * med_rng[i]
                and close[i] > entry_price
            )

            time_hit = bars_held >= hold_max

            if stop_hit or target_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
            continue

        if is_h16[i]:
            if (
                not np.isnan(h12_rng[i])
                and not np.isnan(h12_med[i])
                and not np.isnan(h12_high[i])
            ):
                cond1 = h12_rng[i] <= open_rng_mult * h12_med[i]
                cond2 = close[i] > h12_high[i]

                bar_h = high[i] - low[i]
                cond3 = bar_h > 0 and close[i] >= low[i] + close_frac * bar_h

                if cond1 and cond2 and cond3:
                    entries_arr[i] = True
                    in_position = True
                    stop_level = low[i]
                    entry_price = close[i]
                    bars_held = 0

    entries[:] = entries_arr
    exits[:] = exits_arr
    return entries, exits