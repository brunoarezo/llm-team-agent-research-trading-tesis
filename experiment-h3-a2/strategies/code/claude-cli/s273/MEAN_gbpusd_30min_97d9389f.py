import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_banda": (10, 40, "int"),
    "k_banda": (1.2, 3.0, "float"),
    "n_hold": (3, 30, "int"),
    "vol_mult": (0.8, 2.5, "float"),
}


def indicators(df, n_banda, k_banda, n_hold, vol_mult):
    close = df["close"]
    volume = df["volume"]

    sma = close.rolling(n_banda, min_periods=n_banda).mean()
    std = close.rolling(n_banda, min_periods=n_banda).std()

    banda_inferior = sma - k_banda * std
    vol_media = volume.rolling(n_banda, min_periods=n_banda).mean()

    perforacion = close < banda_inferior
    perforacion_prev = perforacion.shift(1).fillna(False).astype(bool)

    reingreso = (~perforacion) & perforacion_prev

    volumen_alto = volume > (vol_media * vol_mult)
    volumen_alto_prev = volumen_alto.shift(1).fillna(False).astype(bool)

    low_perforacion = df["low"].shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["banda_inferior"] = banda_inferior
    out["vol_media"] = vol_media
    out["perforacion"] = perforacion
    out["reingreso"] = reingreso
    out["volumen_alto_prev"] = volumen_alto_prev
    out["low_perforacion"] = low_perforacion
    out["n_hold"] = n_hold

    return out


def generate_signals(df, n_banda, k_banda, n_hold, vol_mult):
    ind = indicators(df, n_banda, k_banda, n_hold, vol_mult)

    close = df["close"]
    sma = ind["sma"]
    banda_inferior = ind["banda_inferior"]
    low_perforacion = ind["low_perforacion"]

    condicion_entrada = ind["reingreso"] & ind["volumen_alto_prev"] & sma.notna() & banda_inferior.notna()

    entries = condicion_entrada.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    low_referencia = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            precio_cierre = close.iloc[i]

            reversion_completa = precio_cierre >= sma.iloc[i] if not np.isnan(sma.iloc[i]) else False
            tesis_falla = precio_cierre < low_referencia if not np.isnan(low_referencia) else False
            tiempo_agotado = barras_en_posicion >= n_hold

            if reversion_completa or tesis_falla or tiempo_agotado:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                low_referencia = np.nan

        if not en_posicion and entries.iloc[i]:
            en_posicion = True
            barras_en_posicion = 0
            low_referencia = low_perforacion.iloc[i]

    entries = entries & (~exits)

    return entries, exits