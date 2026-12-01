import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (2, 10, "int"),
    "vent": (10, 60, "int"),
    "k_act": (0.5, 1.5, "float"),
    "k_act_exit": (1.2, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_barras, vent, k_act, k_act_exit, hold_max):
    close = df["close"]
    volume = df["volume"]

    cesion = close - close.shift(n_barras)

    vol_medio_reciente = volume.rolling(n_barras).mean()
    vol_medio_ventana = volume.rolling(vent).mean()
    ratio_actividad = vol_medio_reciente / vol_medio_ventana

    sma_vent = close.rolling(vent).mean()

    out = pd.DataFrame(index=df.index)
    out["cesion"] = cesion
    out["vol_medio_reciente"] = vol_medio_reciente
    out["vol_medio_ventana"] = vol_medio_ventana
    out["ratio_actividad"] = ratio_actividad
    out["sma_vent"] = sma_vent
    out["dist_sma"] = close - sma_vent
    out["ratio_actividad_barra"] = volume / vol_medio_ventana
    return out


def generate_signals(df, n_barras, vent, k_act, k_act_exit, hold_max):
    close = df["close"]
    ind = indicators(df, n_barras, vent, k_act, k_act_exit, hold_max)

    cesion_neg = ind["cesion"] < 0
    actividad_deprimida = ind["ratio_actividad"] < k_act
    bajo_media = close < ind["sma_vent"]

    cond_entrada = cesion_neg & actividad_deprimida & bajo_media

    # No entrar en la última barra de la sesión regular (evitar exposición overnight).
    dias = pd.Series(df.index.date, index=df.index)
    ultima_barra_sesion = dias != dias.shift(-1)

    entries = cond_entrada & (~ultima_barra_sesion)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    sobre_media = close > ind["sma_vent"]
    actividad_normalizada = ind["ratio_actividad_barra"] > k_act_exit

    in_position = False
    bars_held = 0
    entry_idx = -1

    entries_arr = entries.values
    sobre_media_arr = sobre_media.fillna(False).values
    actividad_arr = actividad_normalizada.fillna(False).values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                bars_held = 0
                entry_idx = i
            continue

        bars_held = i - entry_idx

        condicion_salida = sobre_media_arr[i] or actividad_arr[i] or (bars_held >= hold_max)
        if condicion_salida:
            exits_arr[i] = True
            in_position = False

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits