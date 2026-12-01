import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (12, 22, "int"),
    "hora_salida": (0, 10, "int"),
    "ret_n": (3, 20, "int"),
    "umbral_ret": (0.001, 0.03, "float"),
    "hold_max": (5, 25, "int"),
}


def indicators(df, hora_entrada, hora_salida, ret_n, umbral_ret, hold_max):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx).astype(float)
    hour = pd.Series(idx.hour, index=idx).astype(float)

    ret_n_int = int(round(ret_n))
    ret_window = df["close"].pct_change(ret_n_int)

    # Ventana horaria de 2h que contiene hora_entrada (funciona aunque
    # hora_entrada no coincida exactamente con la rejilla horaria de las barras)
    friday_entry_window = (
        (dow == 4) & (hour >= float(hora_entrada)) & (hour < float(hora_entrada) + 2.0)
    ).astype(float)

    monday_exit_ok = ((dow == 0) & (hour >= float(hora_salida))).astype(float)

    out = pd.DataFrame(
        {
            "dow": dow,
            "hour": hour,
            "ret_n": ret_window,
            "friday_entry_window": friday_entry_window,
            "monday_exit_ok": monday_exit_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, ret_n, umbral_ret, hold_max):
    ind = indicators(df, hora_entrada, hora_salida, ret_n, umbral_ret, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    friday_window = ind["friday_entry_window"].fillna(0.0).values.astype(bool)
    monday_ok = ind["monday_exit_ok"].fillna(0.0).values.astype(bool)
    dow_vals = ind["dow"].values
    ret_vals = ind["ret_n"].values

    hold_max_int = int(round(hold_max))

    in_position = False
    entry_i = -1

    for i in range(n):
        if not in_position:
            ret_ok = (not np.isnan(ret_vals[i])) and (ret_vals[i] >= -umbral_ret)
            if friday_window[i] and ret_ok:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
        else:
            bars_held = i - entry_i
            if dow_vals[i] == 0 and monday_ok[i]:
                exits.iloc[i] = True
                in_position = False
            elif bars_held >= hold_max_int:
                exits.iloc[i] = True
                in_position = False

    return entries, exits