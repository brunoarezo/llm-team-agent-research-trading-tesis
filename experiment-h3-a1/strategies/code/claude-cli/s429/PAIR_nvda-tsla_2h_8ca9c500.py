import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (15, 120, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "max_hold": (5, 50, "int"),
    "vol_lookback": (60, 300, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold, vol_lookback):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=lookback, min_periods=lookback).mean()
    desv = ratio.rolling(window=lookback, min_periods=lookback).std(ddof=0)

    z = (ratio - media) / desv.replace(0.0, np.nan)

    vol_mediana = desv.rolling(window=vol_lookback, min_periods=vol_lookback).median()
    regimen_activo = desv > vol_mediana

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    out["regimen_activo"] = regimen_activo

    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, max_hold, vol_lookback):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold, vol_lookback)
    z = ind["z"]
    regimen_activo = ind["regimen_activo"].fillna(False)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()
    regimen_vals = regimen_activo.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)
        activo = bool(regimen_vals[i])

        if posicion == 0:
            if valido and activo:
                if zi < -entry_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > entry_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            revertido = valido and (zi >= -exit_z)
            tiempo_agotado = barras_en_posicion >= max_hold
            if revertido or tiempo_agotado:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            revertido = valido and (zi <= exit_z)
            tiempo_agotado = barras_en_posicion >= max_hold
            if revertido or tiempo_agotado:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto