import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal": (20, 70, "int"),
    "vol_mult": (1.2, 3.5, "float"),
    "salida_canal": (5, 25, "int"),
}


def indicators(df, canal, vol_mult, salida_canal):
    close = df["close"]
    volume = df["volume"]

    # Techo visible: máximo de los cierres de las `canal` barras anteriores,
    # excluyendo la barra actual (shift(1) antes del rolling).
    hhc = close.shift(1).rolling(window=canal, min_periods=canal).max()

    # Mediana del volumen de tics de las `canal` barras previas (excluida la actual).
    vol_mediana = volume.shift(1).rolling(window=canal, min_periods=canal).median()

    # Umbral de volumen que define "explosión de tics".
    vol_umbral = vol_mediana * vol_mult

    # Mínimo de los cierres de las últimas `salida_canal` barras (excluida la actual),
    # usado como nivel de salida (canal corto).
    llc_salida = close.shift(1).rolling(window=salida_canal, min_periods=salida_canal).min()

    out = pd.DataFrame(index=df.index)
    out["hhc"] = hhc
    out["vol_mediana"] = vol_mediana
    out["vol_umbral"] = vol_umbral
    out["llc_salida"] = llc_salida
    out["close"] = close
    out["volume"] = volume
    return out


def generate_signals(df, canal, vol_mult, salida_canal):
    ind = indicators(df, canal, vol_mult, salida_canal)

    close = ind["close"]
    volume = ind["volume"]
    hhc = ind["hhc"]
    vol_umbral = ind["vol_umbral"]
    llc_salida = ind["llc_salida"]

    valid_entry = hhc.notna() & vol_umbral.notna()
    entries = (close > hhc) & (volume > vol_umbral) & valid_entry

    valid_exit = llc_salida.notna()
    exits = (close < llc_salida) & valid_exit

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits