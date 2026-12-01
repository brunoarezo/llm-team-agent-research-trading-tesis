import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_win": (18, 54, "int"),
    "a_max": (0.5, 0.95, "float"),
    "k_act": (2, 8, "int"),
    "hold_max": (1, 8, "int"),
}


def indicators(df, n_win, a_max, k_act, hold_max):
    close = df["close"]
    volume = df["volume"]
    hour = pd.Series(df.index.hour, index=df.index)

    # Mediana de los ultimos n_win cierres (incluye la barra actual, causal).
    median_close = close.rolling(window=n_win, min_periods=n_win).median()

    # Media de volumen de las ultimas k_act barras (incluye la barra actual, causal).
    act_mean = volume.rolling(window=k_act, min_periods=k_act).mean()

    # vref: mediana de volumen de las ultimas 20 barras con la MISMA hora del broker
    # (constante fija de la idea, independiente de n_win).
    vref = pd.Series(np.nan, index=df.index, dtype=float)
    for h in hour.unique():
        mask = (hour == h).values
        vref.loc[mask] = volume.loc[mask].rolling(window=20, min_periods=20).median().values

    out = pd.DataFrame(
        {
            "median_close": median_close,
            "act_mean": act_mean,
            "vref": vref,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_win, a_max, k_act, hold_max):
    ind = indicators(df, n_win, a_max, k_act, hold_max)
    median_close = ind["median_close"]
    act_mean = ind["act_mean"]
    vref = ind["vref"]
    hour = ind["hour"]

    close = df["close"]
    operable = hour != 0

    valid = median_close.notna() & act_mean.notna() & vref.notna()

    # Condicion de entrada: direccion (cierre sobre la mediana) + actividad por
    # debajo de la norma de la hora, solo en barra operable.
    raw_entry = valid & operable & (close > median_close) & (act_mean <= a_max * vref)

    # Condiciones de salida crudas (precio y actividad excesiva).
    raw_exit_price = valid & (close < median_close)
    raw_exit_act = valid & (act_mean > 1.60 * vref)

    n = len(df)
    operable_arr = operable.values
    raw_entry_arr = raw_entry.values
    exit_price_arr = raw_exit_price.values
    exit_act_arr = raw_exit_act.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_exit = False
    entry_bar = -1

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                pending_exit = False
                entry_bar = i
        else:
            if not pending_exit:
                bars_held = i - entry_bar
                cond_time = bars_held >= hold_max
                cond_price = exit_price_arr[i]
                cond_act = exit_act_arr[i]
                if cond_time or cond_price or cond_act:
                    pending_exit = True
            if pending_exit and operable_arr[i]:
                exits[i] = True
                in_position = False
                pending_exit = False
                entry_bar = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits