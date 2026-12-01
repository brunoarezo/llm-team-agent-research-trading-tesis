import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "act_win": (10, 100, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, z_win, act_win, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    log_ratio = np.log(close_a / close_b)

    mean = log_ratio.rolling(z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(z_win, min_periods=z_win).std()
    zscore = (log_ratio - mean) / std.replace(0, np.nan)

    med_vol_a = vol_a.rolling(act_win, min_periods=act_win).median()
    med_vol_b = vol_b.rolling(act_win, min_periods=act_win).median()

    activo_a = vol_a > med_vol_a
    activo_b = vol_b > med_vol_b
    ambos_activos = activo_a & activo_b

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["med_vol_a"] = med_vol_a
    out["med_vol_b"] = med_vol_b
    out["ambos_activos"] = ambos_activos

    return out


def generate_signals(df_a, df_b, z_win, act_win, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, z_win, act_win, z_in, z_out, hold_max)
    z = ind["zscore"]
    activos = ind["ambos_activos"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valido = z.notna() & activos

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    valido_vals = valido.values

    for i in range(n):
        zi = z_vals[i]
        vi = valido_vals[i]

        if posicion == 0:
            if vi and zi < -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif vi and zi > z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            salir = False
            if not np.isnan(zi) and zi >= -z_out:
                salir = True
            if barras_en_posicion >= hold_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir = False
            if not np.isnan(zi) and zi <= z_out:
                salir = True
            if barras_en_posicion >= hold_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto