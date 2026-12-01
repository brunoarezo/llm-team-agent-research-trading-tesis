import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 22, "int"),
    "ret_n": (3, 20, "int"),
    "hora_salida": (0, 22, "int"),
    "tp_pct": (1.0, 15.0, "float"),
    "hold_max": (10, 40, "int"),
}


def indicators(df, hora_entrada, ret_n, hora_salida, tp_pct, hold_max):
    close = df["close"]
    ret_acum = close.pct_change(ret_n)

    dow = df.index.dayofweek  # 0=lunes ... 5=sabado, 6=domingo
    hour = df.index.hour

    is_sat = pd.Series(dow == 5, index=df.index)
    is_mon = pd.Series(dow == 0, index=df.index)

    hora_entrada_ok = pd.Series(hour >= hora_entrada, index=df.index)
    hora_salida_ok = pd.Series(hour >= hora_salida, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_acum"] = ret_acum
    out["is_sat"] = is_sat.astype(float)
    out["is_mon"] = is_mon.astype(float)
    out["hora_entrada_ok"] = hora_entrada_ok.astype(float)
    out["hora_salida_ok"] = hora_salida_ok.astype(float)
    return out


def generate_signals(df, hora_entrada, ret_n, hora_salida, tp_pct, hold_max):
    close = df["close"]
    n = len(df)

    ret_acum = close.pct_change(ret_n)

    dow = df.index.dayofweek
    hour = df.index.hour

    is_sat = (dow == 5)
    is_mon = (dow == 0)

    hora_entrada_ok = (hour >= hora_entrada)
    hora_salida_ok = (hour >= hora_salida)

    ret_acum_neg = (ret_acum < 0).to_numpy()

    entry_candidate = is_sat & hora_entrada_ok & ret_acum_neg
    exit_candidate = is_mon & hora_salida_ok

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()

    in_position = False
    entry_price = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            price_now = close_vals[i]
            ret_since_entry = (price_now / entry_price - 1.0) * 100.0

            hit_tp = ret_since_entry >= tp_pct
            hit_monday = bool(exit_candidate[i])
            hit_max_hold = bars_since_entry >= hold_max

            if hit_tp or hit_monday or hit_max_hold:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_since_entry = 0
        else:
            if entry_candidate[i]:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s