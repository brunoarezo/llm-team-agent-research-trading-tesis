import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 40, "int"),
    "k_caida": (1.0, 4.0, "float"),
    "q_volumen": (1.2, 3.5, "float"),
    "barras_salida": (3, 20, "int"),
}


def indicators(df, ventana, k_caida, q_volumen, barras_salida):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(ventana, min_periods=ventana).std()
    vol_median = volume.rolling(ventana, min_periods=ventana).median()

    ret_shift1 = ret.shift(1)
    ret_std_shift1 = ret_std.shift(1)
    vol_shift1 = volume.shift(1)
    vol_median_shift1 = vol_median.shift(1)
    low_shift1 = low.shift(1)
    close_shift2 = close.shift(2)

    umbral_caida = -k_caida * ret_std_shift1
    umbral_volumen = q_volumen * vol_median_shift1

    capitulacion = (ret_shift1 < umbral_caida) & (vol_shift1 > umbral_volumen)
    no_extiende_minimo = low >= low_shift1

    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret_shift1
    out["ret_std_prev"] = ret_std_shift1
    out["umbral_caida"] = umbral_caida
    out["vol_prev"] = vol_shift1
    out["umbral_volumen"] = umbral_volumen
    out["capitulacion"] = capitulacion.astype(float)
    out["no_extiende_minimo"] = no_extiende_minimo.astype(float)
    out["low_prev"] = low_shift1
    out["close_prev2"] = close_shift2

    return out


def generate_signals(df, ventana, k_caida, q_volumen, barras_salida):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(ventana, min_periods=ventana).std()
    vol_median = volume.rolling(ventana, min_periods=ventana).median()

    ret_shift1 = ret.shift(1)
    ret_std_shift1 = ret_std.shift(1)
    vol_shift1 = volume.shift(1)
    vol_median_shift1 = vol_median.shift(1)
    low_shift1 = low.shift(1)
    close_shift2 = close.shift(2)

    umbral_caida = -k_caida * ret_std_shift1
    umbral_volumen = q_volumen * vol_median_shift1

    capitulacion = (ret_shift1 < umbral_caida) & (vol_shift1 > umbral_volumen)
    no_extiende_minimo = low >= low_shift1

    entries = (capitulacion & no_extiende_minimo).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    close_vals = close.values
    low_prev_vals = low_shift1.values
    close_prev2_vals = close_shift2.values

    for i in entry_idx:
        salida_tiempo = min(i + barras_salida, n - 1)
        invalidacion_nivel = low_prev_vals[i]
        recuperacion_nivel = close_prev2_vals[i]

        exit_j = salida_tiempo
        for j in range(i + 1, salida_tiempo + 1):
            if close_vals[j] <= invalidacion_nivel:
                exit_j = j
                break
            if not np.isnan(recuperacion_nivel) and close_vals[j] > recuperacion_nivel:
                exit_j = j
                break
        exits.iloc[exit_j] = True

    return entries, exits