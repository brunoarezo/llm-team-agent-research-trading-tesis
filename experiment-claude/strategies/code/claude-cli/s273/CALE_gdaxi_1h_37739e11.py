import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (12, 20, "int"),
    "umbral_caida": (0.01, 0.08, "float"),
    "hold_dias": (1, 5, "int"),
}


def indicators(df, hora_cierre, umbral_caida, hold_dias):
    idx = df.index
    dates = idx.date

    # Cierre diario "cerrado" (última barra observada de cada día) y su
    # retorno respecto al día de trading previo.
    daily_close = df["close"].groupby(dates).last()
    daily_ret = daily_close.pct_change()
    prev_day_ret_map = daily_ret.shift(1)  # retorno del día previo al día d
    prev_day_return = pd.Series(dates, index=idx).map(prev_day_ret_map)

    # Mínimo intradía acumulado (causal): en cada barra, el mínimo desde el
    # inicio de ese día hasta esa barra inclusive.
    running_day_low = df["low"].groupby(dates).cummin()

    hours = pd.Series(idx.hour, index=idx).astype(float)
    weekday = pd.Series(idx.dayofweek, index=idx).astype(float)

    mask_hour = hours >= hora_cierre
    cum_per_day = mask_hour.groupby(dates).cumsum()
    is_close_bar = (mask_hour & (cum_per_day == 1)).astype(float)

    # Margen continuo respecto al umbral de colapso: positivo = no hubo
    # colapso el día previo (condición de entrada permitida).
    crash_margin = prev_day_return + umbral_caida

    out = pd.DataFrame(index=idx)
    out["prev_day_return"] = prev_day_return
    out["crash_margin"] = crash_margin
    out["running_day_low"] = running_day_low
    out["hour"] = hours
    out["weekday"] = weekday
    out["is_close_bar"] = is_close_bar
    out["hold_dias_param"] = float(hold_dias)
    return out


def generate_signals(df, hora_cierre, umbral_caida, hold_dias):
    idx = df.index
    n = len(df)
    dates = idx.date
    hours = idx.hour
    weekday = idx.dayofweek

    low = df["low"].to_numpy()

    # Cierre diario y retorno del día previo (usando solo días ya cerrados).
    daily_close = df["close"].groupby(dates).last()
    daily_ret = daily_close.pct_change()
    prev_day_ret_map = daily_ret.shift(1)

    unique_dates = daily_close.index
    date_to_idx = {d: i for i, d in enumerate(unique_dates)}
    prev_ret_values = prev_day_ret_map.reindex(unique_dates).to_numpy()

    # Mínimo intradía causal (running cummin) por barra.
    running_day_low = df["low"].groupby(dates).cummin().to_numpy()

    # Primera barra del día cuya hora alcanza/supera hora_cierre.
    mask_hour = hours >= hora_cierre
    cum_per_day = pd.Series(mask_hour, index=idx).groupby(dates).cumsum().to_numpy()
    is_close_bar = mask_hour & (cum_per_day == 1)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_low_level = np.nan
    entry_date_idx = -1

    for i in range(n):
        d = dates[i]

        if in_position:
            # Salida por rotura del mínimo del día de entrada.
            if low[i] < entry_low_level:
                exits[i] = True
                in_position = False
            elif is_close_bar[i]:
                cur_idx = date_to_idx.get(d, -1)
                if cur_idx >= 0 and (cur_idx - entry_date_idx) >= hold_dias:
                    exits[i] = True
                    in_position = False

        if (not in_position) and is_close_bar[i]:
            wd = weekday[i]
            if wd == 1 or wd == 2:  # martes o miércoles
                di = date_to_idx.get(d, -1)
                if di >= 0:
                    pdr = prev_ret_values[di]
                    if not np.isnan(pdr) and pdr > -umbral_caida:
                        entries[i] = True
                        in_position = True
                        entry_date_idx = di
                        entry_low_level = running_day_low[i]

    return pd.Series(entries, index=idx), pd.Series(exits, index=idx)