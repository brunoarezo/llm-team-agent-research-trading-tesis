import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (10, 60, "int"),      # ventana para media móvil, desviación típica y mediana de volumen
    "K": (3, 15, "int"),       # barras de lookback para el retorno acumulado
    "Z": (1.0, 3.0, "float"),  # umbral en desviaciones típicas para el retorno acumulado
    "B": (1.0, 3.0, "float"),  # multiplicador de la banda inferior sobre la media móvil
    "H": (2, 20, "int"),       # máximo de barras en posición antes de salir por tiempo
}


def indicators(df, N, K, Z, B, H):
    close = df["close"]
    volume = df["volume"]

    # Retorno acumulado de las últimas K barras (sin usar información futura)
    ret_K = close / close.shift(K) - 1.0

    # Desviación típica de ese retorno acumulado, medida sobre las últimas N barras
    std_retK = ret_K.rolling(window=N, min_periods=N).std()

    # Z-score de la aceleración reciente
    z_score = ret_K / std_retK.replace(0.0, np.nan)

    # Mediana de volumen (actividad de tics) de las últimas N barras
    vol_median_N = volume.rolling(window=N, min_periods=N).median()

    # Media móvil de N barras y su banda inferior
    ma_N = close.rolling(window=N, min_periods=N).mean()
    std_N = close.rolling(window=N, min_periods=N).std()
    lower_band = ma_N - B * std_N

    out = pd.DataFrame(index=df.index)
    out["ret_K"] = ret_K
    out["std_retK"] = std_retK
    out["z_score"] = z_score
    out["vol_median_N"] = vol_median_N
    out["ma_N"] = ma_N
    out["std_N"] = std_N
    out["lower_band"] = lower_band
    return out


def generate_signals(df, N, K, Z, B, H):
    ind = indicators(df, N, K, Z, B, H)
    close = df["close"]
    volume = df["volume"]

    # (a) retorno acumulado muy negativo en relación a su propia volatilidad
    cond_a = ind["z_score"] < -Z
    # (b) actividad de tics decreciente: volumen actual por debajo de la mediana reciente
    cond_b = volume < ind["vol_median_N"]
    # (c) precio por debajo de la banda inferior de la media móvil
    cond_c = close < ind["lower_band"]

    raw_entry = (cond_a & cond_b & cond_c).fillna(False)

    # Cruce al alza del precio sobre la media móvil (solo con datos pasados y actuales)
    cross_up = (close > ind["ma_N"]) & (close.shift(1) <= ind["ma_N"].shift(1))
    cross_up = cross_up.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_vals = raw_entry.values
    cross_up_vals = cross_up.values

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if cross_up_vals[i] or bars_held >= H:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits