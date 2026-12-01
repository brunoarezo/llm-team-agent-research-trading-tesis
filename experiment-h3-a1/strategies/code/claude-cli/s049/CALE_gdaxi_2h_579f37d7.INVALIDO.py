import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (14, 20, "int"),
    "exit_hour": (6, 12, "int"),
    "min_week_ret": (-0.20, 0.0, "float"),
    "hold_max": (15, 40, "int"),
    "week_lookback": (3, 5, "int"),
}


def _week_return(close, week_lookback):
    # Retorno acumulado a lo largo de la semana usando barras ya cerradas:
    # compara el cierre actual con el cierre de hace `week_lookback` barras
    # (aprox. inicio de semana en timeframe 2h), sin usar datos futuros.
    past = close.shift(week_lookback)
    ret = (close - past) / past
    return ret


def indicators(df, entry_hour, exit_hour, min_week_ret, hold_max, week_lookback):
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)  # lunes=0, viernes=4

    week_ret = _week_return(df["close"], week_lookback)

    is_friday_entry_bar = (dow == 4) & (hour == entry_hour)
    is_monday_exit_bar = (dow == 0) & (hour == exit_hour)

    out = pd.DataFrame(index=idx)
    out["hour"] = hour
    out["dow"] = dow
    out["week_ret"] = week_ret
    out["is_friday_entry_bar"] = is_friday_entry_bar.astype(float)
    out["is_monday_exit_bar"] = is_monday_exit_bar.astype(float)
    return out


def generate_signals(df, entry_hour, exit_hour, min_week_ret, hold_max, week_lookback):
    idx = df.index
    n = len(idx)
    hour = idx.hour
    dow = idx.dayofweek

    week_ret = _week_return(df["close"], week_lookback)

    is_friday_entry_bar = (dow == 4) & (hour == entry_hour)
    is_monday_exit_bar = (dow == 0) & (hour == exit_hour)

    # Condición de filtro: no comprar tras semana de desplome severo.
    week_ret_filled = week_ret.fillna(0.0)
    week_ok = week_ret_filled >= min_week_ret

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_bar_idx = -1  # posición de la barra donde se entró (índice entero)
    in_position = False

    friday_entry_np = is_friday_entry_bar.to_numpy()
    monday_exit_np = is_monday_exit_bar.to_numpy()
    week_ok_np = week_ok.to_numpy()

    for i in range(n):
        if not in_position:
            if friday_entry_np[i] and week_ok_np[i]:
                entries_arr[i] = True
                in_position = True
                entry_bar_idx = i
        else:
            bars_held = i - entry_bar_idx
            # Salida normal: barra de apertura del lunes siguiente a la entrada.
            if monday_exit_np[i] and bars_held > 0:
                exits_arr[i] = True
                in_position = False
                entry_bar_idx = -1
            # Salida forzosa por tiempo máximo (festivo del lunes, datos faltantes, etc.)
            elif bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_bar_idx = -1

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits