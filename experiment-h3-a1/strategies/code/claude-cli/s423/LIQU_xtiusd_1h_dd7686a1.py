import pandas as pd
import numpy as np

PARAM_SPACE = {
    "print_hour": (10, 20, "int"),
    "drop_atr": (0.3, 2.0, "float"),
    "atr_window": (12, 96, "int"),
    "hold_bars": (2, 16, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, print_hour, drop_atr, atr_window, hold_bars):
    tr = _true_range(df)
    # ATR calculado hasta la barra anterior (no incluye la barra actual)
    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean().shift(1)

    bar_return = (df["close"] - df["open"]) / df["open"]

    hour = df.index.hour
    weekday = df.index.weekday  # 0=lunes, 2=miércoles

    is_report_hour = pd.Series(
        (hour == print_hour) & (weekday == 2), index=df.index
    )

    drop_magnitude = (df["open"] - df["close"]).clip(lower=0)
    threshold = drop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["is_report_hour"] = is_report_hour
    out["drop_magnitude"] = drop_magnitude
    out["threshold"] = threshold
    out["excess_drop"] = drop_magnitude - threshold
    return out


def generate_signals(df, print_hour, drop_atr, atr_window, hold_bars):
    ind = indicators(df, print_hour, drop_atr, atr_window, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_report_hour = ind["is_report_hour"].values
    bar_return = ind["bar_return"].values
    excess_drop = ind["excess_drop"].values
    atr_vals = ind["atr"].values
    open_vals = df["open"].values
    close_vals = df["close"].values
    weekday_vals = df.index.weekday.values

    valid_entry = (
        is_report_hour
        & (bar_return < 0)
        & (excess_drop > 0)
        & ~np.isnan(atr_vals)
    )

    in_position = False
    entry_idx = -1
    entry_open_level = np.nan
    position_weekday = -1

    for i in range(n):
        if not in_position and valid_entry[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_open_level = open_vals[i]
            position_weekday = weekday_vals[i]
            continue

        if in_position:
            bars_held = i - entry_idx
            recovered = close_vals[i] >= entry_open_level
            timed_out = bars_held >= hold_bars
            # cierre forzoso de fin de semana: si cambia la semana (el weekday
            # de la barra actual es menor que el de entrada, es decir se
            # produjo un salto hacia atras en el ciclo semanal, o directamente
            # ya no es el mismo miercoles/jueves/viernes de esa semana)
            week_rollover = weekday_vals[i] < position_weekday

            if recovered or timed_out or week_rollover:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_open_level = np.nan
                position_weekday = -1

    # Si queda abierta al final de los datos, forzar cierre en la ultima barra
    if in_position and n > 0:
        exits.iloc[-1] = True

    entries = entries & ~exits
    return entries, exits