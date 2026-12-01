import numpy as np
import pandas as pd

PARAM_SPACE = {
    "close_range_pct": (0.1, 0.6, "float"),
    "range_bars": (2, 10, "int"),
    "hold_bars": (1, 8, "int"),
    "stop_pct": (0.005, 0.03, "float"),
}


def _closing_bar_mask(df):
    # Barra de 2h cuyo cierre coincide con el final de la sesión de contado
    # de EE. UU. (16:00 hora de mercado). Si el timestamp marca el INICIO
    # de la barra, la barra que cierra la sesión de contado es la que
    # comienza a las 14:00 (14:00-16:00). Se determina solo por la hora de
    # la barra, nunca por datos de la barra en curso.
    hours = df.index.hour
    return hours == 14


def indicators(df, close_range_pct, range_bars, hold_bars, stop_pct):
    range_bars = int(range_bars)
    hold_bars = int(hold_bars)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Rango causal de las últimas range_bars barras (incluida la actual),
    # calculado barra a barra, sin usar información futura.
    roll_high = high.rolling(window=range_bars, min_periods=range_bars).max()
    roll_low = low.rolling(window=range_bars, min_periods=range_bars).min()

    span = (roll_high - roll_low).replace(0, np.nan)
    close_range_pos = (close - roll_low) / span

    is_closing_bar = pd.Series(_closing_bar_mask(df), index=df.index).astype(int)

    out = pd.DataFrame(index=df.index)
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["close_range_pos"] = close_range_pos
    out["is_closing_bar"] = is_closing_bar
    return out


def generate_signals(df, close_range_pct, range_bars, hold_bars, stop_pct):
    range_bars = int(range_bars)
    hold_bars = int(hold_bars)

    ind = indicators(df, close_range_pct, range_bars, hold_bars, stop_pct)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_closing_bar = ind["is_closing_bar"].to_numpy()
    close_range_pos = ind["close_range_pos"].to_numpy()
    close_vals = close.to_numpy()

    in_position = False
    entry_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            px = close_vals[i]

            hit_stop = (not np.isnan(entry_price)) and (
                px <= entry_price * (1.0 - stop_pct)
            )
            hit_hold = bars_held >= hold_bars

            if hit_stop or hit_hold:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_held = 0
            # mientras esté en posición no se evalúan nuevas entradas
            continue

        pos_val = close_range_pos[i]
        if (
            is_closing_bar[i] == 1
            and not np.isnan(pos_val)
            and pos_val <= close_range_pct
        ):
            entries.iloc[i] = True
            in_position = True
            entry_price = close_vals[i]
            bars_held = 0

    return entries, exits