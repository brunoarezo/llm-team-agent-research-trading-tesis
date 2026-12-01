import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura_londres": (6, 9, "int"),    # hora (en el índice) de la barra de apertura de la sesión de Londres
    "hora_fijacion": (14, 18, "int"),          # hora (en el índice) de la fijación WM/Reuters (16:00 Londres nominal)
    "umbral": (0.03, 0.6, "float"),            # caída acumulada mínima desde apertura de Londres, en % (positivo)
    "hold_bars": (1, 6, "int"),                # barras de 1h que se mantiene la posición tras la hora de fijación
    "stop_pct": (0.1, 1.5, "float"),           # stop de pérdida adversa, en %
}


def indicators(df, hora_apertura_londres, hora_fijacion, umbral, hold_bars, stop_pct):
    hours = pd.Series(df.index.hour, index=df.index)
    dates = df.index.normalize()

    # Precio de open de la barra de apertura de Londres, propagado hacia adelante
    # dentro del mismo día (ffill causal: solo usa valores pasados).
    is_london_open_bar = hours == hora_apertura_londres
    london_open_price = df["open"].where(is_london_open_bar)
    london_open_price = london_open_price.groupby(dates).ffill()

    cum_return_from_london_open = df["close"] / london_open_price - 1.0

    entry_hour = (hora_fijacion - 1) % 24
    exit_hour = (hora_fijacion + hold_bars) % 24

    out = pd.DataFrame(index=df.index)
    out["hour"] = hours
    out["london_open_price"] = london_open_price
    out["cum_return_from_london_open"] = cum_return_from_london_open
    out["is_entry_hour"] = hours == entry_hour
    out["is_exit_hour"] = hours == exit_hour
    out["umbral_frac"] = umbral / 100.0
    out["stop_pct_frac"] = stop_pct / 100.0

    return out


def generate_signals(df, hora_apertura_londres, hora_fijacion, umbral, hold_bars, stop_pct):
    ind = indicators(df, hora_apertura_londres, hora_fijacion, umbral, hold_bars, stop_pct)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    is_entry_hour = ind["is_entry_hour"].to_numpy()
    is_exit_hour = ind["is_exit_hour"].to_numpy()
    cum_return = ind["cum_return_from_london_open"].to_numpy()

    umbral_frac = umbral / 100.0
    stop_frac = stop_pct / 100.0

    in_position = False
    entry_price = np.nan

    # Bucle causal hacia adelante: en cada barra solo se usa información
    # disponible hasta el cierre de esa misma barra (ya cerrada).
    for i in range(n):
        if in_position:
            adverse_return = (close[i] / entry_price) - 1.0
            hit_stop = adverse_return < -stop_frac
            hit_time = bool(is_exit_hour[i])
            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
            continue

        c = cum_return[i]
        cond = bool(is_entry_hour[i]) and (not np.isnan(c)) and (c < -umbral_frac)
        if cond:
            entries.iloc[i] = True
            in_position = True
            entry_price = close[i]

    return entries, exits