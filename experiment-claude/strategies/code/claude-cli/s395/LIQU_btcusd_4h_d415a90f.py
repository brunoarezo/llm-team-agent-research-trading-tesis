import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_media": (50, 200, "int"),
    "z_entrada": (-2.5, -1.5, "float"),
    "vol_tics_mult": (1.5, 3.0, "float"),
    "hold_bars": (6, 24, "int"),
}


def indicators(df, ventana_media, z_entrada, vol_tics_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    media = close.rolling(window=ventana_media, min_periods=ventana_media).mean()
    sd = close.rolling(window=ventana_media, min_periods=ventana_media).std()
    z = (close - media) / sd

    vol_med = volume.rolling(window=ventana_media, min_periods=ventana_media).mean()

    rango = high - low
    pos_en_rango = (close - low) / rango.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["sd"] = sd
    out["z"] = z
    out["vol_med"] = vol_med
    out["pos_en_rango"] = pos_en_rango
    return out


def generate_signals(df, ventana_media, z_entrada, vol_tics_mult, hold_bars):
    ind = indicators(df, ventana_media, z_entrada, vol_tics_mult, hold_bars)
    close = df["close"]
    volume = df["volume"]

    z = ind["z"]
    vol_med = ind["vol_med"]
    pos_en_rango = ind["pos_en_rango"]

    # Señal calculada sobre la barra ya cerrada; la entrada/salida real se
    # aplica en la barra siguiente mediante shift(1), evitando look-ahead.
    cond_z = z <= z_entrada
    cond_vol = volume >= (vol_tics_mult * vol_med)
    cond_absorcion = pos_en_rango > 0.25

    señal_entrada_cruda = cond_z & cond_vol & cond_absorcion
    entradas = señal_entrada_cruda.shift(1).fillna(False).astype(bool)

    señal_salida_z_cruda = z >= 0
    salida_por_z = señal_salida_z_cruda.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_por_z.iloc[i] or barras_en_posicion >= hold_bars:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if entradas.iloc[i] and not en_posicion:
            en_posicion = True
            barras_en_posicion = 0

    return entradas, exits