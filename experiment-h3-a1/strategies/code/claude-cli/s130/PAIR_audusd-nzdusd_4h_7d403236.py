import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (60, 400, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.1, 1.2, "float"),
    "vol_lookback": (200, 800, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, vol_lookback, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    ratio = (log_a - log_b).reindex(close_a.index)

    media = ratio.rolling(lookback, min_periods=lookback).mean()
    std = ratio.rolling(lookback, min_periods=lookback).std()

    z = (ratio - media) / std.replace(0, np.nan)

    # Filtro de actividad: la dispersión actual debe superar su propia
    # mediana histórica (rolling, sin usar el futuro) para evitar operar
    # cuando el spread está "muerto".
    std_mediana = std.rolling(vol_lookback, min_periods=vol_lookback).median()
    std_activo = std > std_mediana

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "std": std,
            "z": z,
            "std_mediana": std_mediana,
            "std_activo": std_activo,
        },
        index=close_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, vol_lookback, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, vol_lookback, hold_max)
    z = ind["z"]
    std_activo = ind["std_activo"].fillna(False)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    activo_vals = std_activo.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        activo_i = activo_vals[i]

        if np.isnan(zi):
            # Sin dato válido: no se puede evaluar ni entrar ni salir por z.
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if activo_i and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif activo_i and zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto