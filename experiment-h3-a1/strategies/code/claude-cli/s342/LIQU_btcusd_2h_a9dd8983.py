import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (0.5, 3.0, "float"),
    "vol_window": (10, 60, "int"),
    "barras_finales": (1, 12, "int"),
    "hold_max": (4, 40, "int"),
}


def _bars_to_monday(index):
    # Para cada barra, horas hasta el proximo lunes 00:00, puramente a partir
    # de su propio timestamp (dato conocido en el momento del cierre de la
    # barra, sin usar informacion de barras futuras).
    weekday = index.weekday.to_numpy()
    hour = index.hour.to_numpy()
    days_until_monday = (7 - weekday) % 7
    # Timestamp de medianoche del dia actual
    midnight = index.normalize()
    next_monday = midnight + pd.to_timedelta(days_until_monday, unit="D")
    delta_hours = (next_monday - index).total_seconds() / 3600.0
    bars_to_monday = delta_hours / 2.0
    return bars_to_monday


def indicators(df, umbral_caida, vol_window, barras_finales, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    idx = df.index
    weekday = idx.weekday
    hour = idx.hour

    # Ultimo cierre conocido de la barra final del viernes (hora 22, bar
    # 2h que cierra el viernes). Se propaga hacia adelante solo con datos
    # ya conocidos (ffill es causal: usa el ultimo valor pasado disponible).
    friday_last_bar = (weekday == 4) & (hour == 22)
    friday_close_raw = close.where(friday_last_bar)
    friday_close = friday_close_raw.ffill()

    ret_since_friday = close / friday_close - 1.0

    ret_2h = close.pct_change()
    std_returns = ret_2h.rolling(vol_window, min_periods=vol_window).std()

    bars_to_monday = pd.Series(_bars_to_monday(idx), index=idx)
    is_weekend = pd.Series((weekday == 5) | (weekday == 6), index=idx)

    midpoint = (high + low) / 2.0

    condition_A = (ret_since_friday < 0) & (
        ret_since_friday.abs() > umbral_caida * std_returns
    )
    condition_B = is_weekend & (bars_to_monday >= 1) & (bars_to_monday <= barras_finales)
    condition_C = close > midpoint

    out = pd.DataFrame(
        {
            "friday_close": friday_close,
            "ret_since_friday": ret_since_friday,
            "std_returns": std_returns,
            "bars_to_monday": bars_to_monday,
            "midpoint": midpoint,
            "condition_A": condition_A.astype(float),
            "condition_B": condition_B.astype(float),
            "condition_C": condition_C.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, umbral_caida, vol_window, barras_finales, hold_max):
    ind = indicators(df, umbral_caida, vol_window, barras_finales, hold_max)
    close = df["close"]

    condition = (
        (ind["condition_A"] > 0.5)
        & (ind["condition_B"] > 0.5)
        & (ind["condition_C"] > 0.5)
    ).fillna(False)

    friday_close = ind["friday_close"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    friday_close_entry = None

    cond_vals = condition.to_numpy()
    close_vals = close.to_numpy()
    friday_close_vals = friday_close.to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            price = close_vals[i]
            recovered = (
                friday_close_entry is not None
                and not np.isnan(friday_close_entry)
                and price >= friday_close_entry
            )
            if recovered or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                friday_close_entry = None
                bars_held = 0
        else:
            if cond_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                friday_close_entry = friday_close_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits