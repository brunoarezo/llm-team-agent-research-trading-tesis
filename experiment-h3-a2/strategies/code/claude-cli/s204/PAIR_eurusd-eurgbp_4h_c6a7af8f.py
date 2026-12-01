import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),        # ventana para media/desviacion del spread y para la ratio de varianzas
    "z_entry": (1.0, 3.0, "float"), # umbral de entrada en z-score
    "vr_k": (2, 20, "int"),         # lag k de la ratio de varianzas (var acumulada k barras vs k * var 1 barra)
    "vr_max": (0.5, 1.5, "float"),  # techo de la ratio de varianzas para considerar el residuo reversivo
    "hold_max": (10, 120, "int"),   # maximo de barras en la posicion antes de forzar el cierre
}

_Z_EXIT = 0.25  # umbral fijo de cruce por cero del z-score para salida


def indicators(df_a, df_b, z_n, z_entry, vr_k, vr_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    media = log_spread.rolling(window=z_n, min_periods=z_n).mean()
    desviacion = log_spread.rolling(window=z_n, min_periods=z_n).std(ddof=0)
    z = (log_spread - media) / desviacion

    # Ratio de varianzas: var(s_t - s_{t-k}) / (k * var(s_t - s_{t-1})) sobre ventana rodante z_n.
    # VR < 1 -> el residuo revierte a la media; VR > 1 -> el residuo tiene tendencia (abstenerse).
    diff_k = log_spread.diff(vr_k)
    diff_1 = log_spread.diff(1)
    var_k = diff_k.rolling(window=z_n, min_periods=z_n).var(ddof=0)
    var_1 = diff_1.rolling(window=z_n, min_periods=z_n).var(ddof=0)
    vr = var_k / (float(vr_k) * var_1)

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "vr": vr,
        },
        index=close_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_n, z_entry, vr_k, vr_max, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entry, vr_k, vr_max, hold_max)
    z = ind["z"]
    vr = ind["vr"]
    idx = ind.index

    valid = z.notna() & vr.notna()

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    z_vals = z.values
    vr_vals = vr.values
    valid_vals = valid.values

    for i in range(len(idx)):
        z_i = z_vals[i]
        vr_i = vr_vals[i]
        v_i = valid_vals[i]

        if position == 0:
            if v_i and vr_i < vr_max:
                if z_i < -z_entry:
                    entries_long.iat[i] = True
                    position = 1
                    bars_held = 0
                elif z_i > z_entry:
                    entries_short.iat[i] = True
                    position = -1
                    bars_held = 0
        else:
            bars_held += 1
            do_exit = False
            if v_i:
                if abs(z_i) < _Z_EXIT:
                    do_exit = True
                elif vr_i >= vr_max:
                    do_exit = True
            if bars_held >= hold_max:
                do_exit = True

            if do_exit:
                if position == 1:
                    exits_long.iat[i] = True
                else:
                    exits_short.iat[i] = True
                position = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short