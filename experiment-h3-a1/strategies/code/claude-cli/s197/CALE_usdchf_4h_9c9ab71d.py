import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_dow": (0, 1, "int"),      # 0=lunes, 1=martes (dia de reapertura de riesgo)
    "entry_hour": (0, 20, "int"),    # hora minima (bar de 4h) del dia de entrada
    "back_n": (1, 18, "int"),        # barras de 4h hacia atras para medir la apreciacion previa del franco
    "hold_bars": (2, 30, "int"),     # barras de 4h maximas en la operacion
    "tp_sd": (0.5, 4.0, "float"),    # take profit en desviaciones tipicas del retorno por barra
}


def indicators(df, entry_dow, entry_hour, back_n, hold_bars, tp_sd):
    close = df["close"]

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # retorno acumulado en las ultimas back_n barras cerradas (causal, sin fuga)
    ret_back = close.pct_change(back_n)

    # retorno por barra y su desviacion tipica movil sobre las ultimas 100 barras cerradas
    bar_ret = close.pct_change(1)
    roll_std = bar_ret.rolling(100).std()

    out = pd.DataFrame(
        {
            "dow": dow,
            "hour": hour,
            "ret_back": ret_back,
            "bar_ret": bar_ret,
            "roll_std": roll_std,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_dow, entry_hour, back_n, hold_bars, tp_sd):
    ind = indicators(df, entry_dow, entry_hour, back_n, hold_bars, tp_sd)
    close = df["close"]

    dow = ind["dow"]
    hour = ind["hour"]
    ret_back = ind["ret_back"]
    roll_std = ind["roll_std"]

    # primera barra cerrada del dia entry_dow con hora >= entry_hour (una vez por semana)
    date_key = df.index.normalize()
    cond_hour_dow = (dow == entry_dow) & (hour >= entry_hour)
    cum_per_day = cond_hour_dow.groupby(date_key).cumsum()
    first_of_day = cond_hour_dow & (cum_per_day == 1)

    # confirmacion: el franco se aprecio en el tramo previo (retorno de usdchf <= 0)
    entry_candidate = first_of_day & (ret_back <= 0)
    entry_candidate = entry_candidate.fillna(False)

    # aproximacion causal del cierre semanal: viernes, ultimo tramo horario de 4h
    forced_exit_mask = (dow == 4) & (hour >= 20)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    roll_std_vals = roll_std.values
    entry_cand_vals = entry_candidate.values
    forced_exit_vals = forced_exit_mask.values

    in_position = False
    entry_price = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_cand_vals[i]:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            cum_ret = close_vals[i] / entry_price - 1.0

            sd = roll_std_vals[i]
            tp_threshold = tp_sd * sd if not math.isnan(sd) else np.inf

            do_exit = (
                bars_held >= hold_bars
                or cum_ret >= tp_threshold
                or forced_exit_vals[i]
            )

            if do_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits