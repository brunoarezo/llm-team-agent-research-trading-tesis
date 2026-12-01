import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tendencia_n": (50, 250, "int"),
    "banda_n": (10, 40, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "act_n": (5, 40, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, tendencia_n, banda_n, k_banda, act_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    media_tendencia = close.rolling(tendencia_n, min_periods=tendencia_n).mean()
    media_banda = close.rolling(banda_n, min_periods=banda_n).mean()
    desv_banda = close.rolling(banda_n, min_periods=banda_n).std()
    banda_inferior = media_banda - k_banda * desv_banda

    media_actividad = volume.rolling(act_n, min_periods=act_n).mean()
    media_actividad_ref = volume.rolling(200, min_periods=200).mean()

    out = pd.DataFrame(index=df.index)
    out["media_tendencia"] = media_tendencia
    out["media_banda"] = media_banda
    out["desv_banda"] = desv_banda
    out["banda_inferior"] = banda_inferior
    out["media_actividad"] = media_actividad
    out["media_actividad_ref"] = media_actividad_ref
    out["tendencia_alcista"] = close > media_tendencia
    out["retroceso"] = close < banda_inferior
    out["actividad_contraida"] = media_actividad < media_actividad_ref
    return out


def generate_signals(df, tendencia_n, banda_n, k_banda, act_n, hold_max):
    ind = indicators(df, tendencia_n, banda_n, k_banda, act_n, hold_max)
    close = df["close"]

    condicion_entrada = (
        ind["tendencia_alcista"]
        & ind["retroceso"]
        & ind["actividad_contraida"]
    ).fillna(False)

    reversion_completa = (close > ind["media_banda"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    cond_entrada_vals = condicion_entrada.to_numpy()
    reversion_vals = reversion_completa.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if cond_entrada_vals[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if reversion_vals[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits