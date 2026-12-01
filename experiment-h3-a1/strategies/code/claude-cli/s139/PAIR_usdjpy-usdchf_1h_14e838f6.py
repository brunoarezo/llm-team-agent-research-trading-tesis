import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "min_amplitude": (0.0005, 0.02, "float"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, min_amplitude):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv
    amplitude = (log_ratio - media).abs()

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["amplitude"] = amplitude
    out["entry_z"] = entry_z
    out["exit_z"] = exit_z
    out["min_amplitude"] = min_amplitude
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, min_amplitude):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, min_amplitude)
    z = ind["z"]
    amplitude = ind["amplitude"]

    valid = z.notna()
    amplitude_ok = amplitude >= min_amplitude

    entradas_largo = valid & amplitude_ok & (z < -entry_z)
    entradas_corto = valid & amplitude_ok & (z > entry_z)

    salidas_largo = valid & (z >= -exit_z)
    salidas_corto = valid & (z <= exit_z)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto