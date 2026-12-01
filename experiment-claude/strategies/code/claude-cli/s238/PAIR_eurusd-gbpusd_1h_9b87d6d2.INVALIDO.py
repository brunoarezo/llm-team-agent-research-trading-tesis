import pandas as pd
import numpy as np

# Ventana horaria del solape Londres-Nueva York (hora de cierre de la barra, UTC).
HORA_INI = 12
HORA_FIN = HORA_INI + 6

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "act_mult": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_exit, act_mult, hold_max):
    ratio = np.log(df_a["close"]) - np.log(df_b["close"])

    ratio_mean = ratio.rolling(ventana, min_periods=ventana).mean().shift(1)
    ratio_std = ratio.rolling(ventana, min_periods=ventana).std().shift(1)
    z = (ratio - ratio_mean) / ratio_std

    vol_a_mean = df_a["volume"].rolling(ventana, min_periods=ventana).mean().shift(1)
    vol_b_mean = df_b["volume"].rolling(ventana, min_periods=ventana).mean().shift(1)

    a_e = df_a["volume"] / vol_a_mean
    a_g = df_b["volume"] / vol_b_mean

    hour = pd.Series(df_a.index.hour, index=df_a.index)
    in_session = (hour >= HORA_INI) & (hour < HORA_FIN)

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "ratio_mean": ratio_mean,
            "ratio_std": ratio_std,
            "z": z,
            "a_e": a_e,
            "a_g": a_g,
            "in_session": in_session,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_exit, act_mult, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_exit, act_mult, hold_max)
    z = ind["z"]
    a_e = ind["a_e"]
    a_g = ind["a_g"]
    in_session = ind["in_session"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0
    bars_in_pos = 0

    for i in range(n):
        zi = z.iloc[i]
        aei = a_e.iloc[i]
        agi = a_g.iloc[i]
        sess = bool(in_session.iloc[i])
        valid = pd.notna(zi) and pd.notna(aei) and pd.notna(agi)

        if position == 0:
            if valid and sess:
                spread_barato = (zi < -umbral_z) and (agi > act_mult * aei)
                spread_caro = (zi > umbral_z) and (aei > act_mult * agi)

                if spread_barato and not spread_caro:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif spread_caro and not spread_barato:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            revertido = valid and (abs(zi) < z_exit)
            tiempo_agotado = bars_in_pos >= hold_max

            if position == 1 and (revertido or tiempo_agotado):
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (revertido or tiempo_agotado):
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto