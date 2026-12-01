import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_bars": (20, 200, "int"),
    "velocidad_bars": (2, 20, "int"),
    "delta_z": (0.2, 2.0, "float"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
}


def indicators(df_a, df_b, lookback_bars, velocidad_bars, delta_z, z_entrada, z_salida):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=lookback_bars, min_periods=lookback_bars).mean()
    desviacion = spread.rolling(window=lookback_bars, min_periods=lookback_bars).std()

    zscore = (spread - media) / desviacion.replace(0.0, np.nan)

    z_delta = zscore.diff(velocidad_bars)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["z_delta"] = z_delta
    return out


def generate_signals(df_a, df_b, lookback_bars, velocidad_bars, delta_z, z_entrada, z_salida):
    ind = indicators(df_a, df_b, lookback_bars, velocidad_bars, delta_z, z_entrada, z_salida)

    zscore = ind["zscore"]
    z_delta = ind["z_delta"]

    filtro_velocidad = z_delta.abs() > delta_z

    entradas_largo = (zscore < -z_entrada) & filtro_velocidad
    entradas_corto = (zscore > z_entrada) & filtro_velocidad

    salidas_largo = zscore > -z_salida
    salidas_corto = zscore < z_salida

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    entradas_largo = entradas_largo & ~entradas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto