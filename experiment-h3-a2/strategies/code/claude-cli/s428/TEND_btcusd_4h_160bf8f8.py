import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (10, 40, "int"),
    "ma_lenta": (100, 250, "int"),
    "extension_atr": (0.5, 2.5, "float"),
    "trail_atr": (2.0, 6.0, "float"),
}


def _atr(df, periodo):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, ma_rapida, ma_lenta, extension_atr, trail_atr):
    close = df["close"]

    sma_rapida = close.rolling(ma_rapida, min_periods=ma_rapida).mean()
    sma_lenta = close.rolling(ma_lenta, min_periods=ma_lenta).mean()
    atr = _atr(df, ma_rapida)

    distancia = close - sma_rapida
    extension_umbral = extension_atr * atr

    tendencia_alineada = (close > sma_rapida) & (sma_rapida > sma_lenta)
    no_extendida = distancia <= extension_umbral

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["atr"] = atr
    out["distancia"] = distancia
    out["extension_umbral"] = extension_umbral
    out["tendencia_alineada"] = tendencia_alineada.astype(float)
    out["no_extendida"] = no_extendida.astype(float)
    out["trail_umbral_mult"] = trail_atr * atr
    return out


def generate_signals(df, ma_rapida, ma_lenta, extension_atr, trail_atr):
    close = df["close"]
    ind = indicators(df, ma_rapida, ma_lenta, extension_atr, trail_atr)

    sma_rapida = ind["sma_rapida"]
    atr = ind["atr"]

    cond_entrada = (
        (close > sma_rapida)
        & (sma_rapida > ind["sma_lenta"])
        & ((close - sma_rapida) <= (extension_atr * atr))
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    max_close_desde_entrada = np.nan

    close_vals = close.values
    sma_rapida_vals = sma_rapida.values
    atr_vals = atr.values
    cond_entrada_vals = cond_entrada.values

    for i in range(n):
        c = close_vals[i]
        sr = sma_rapida_vals[i]
        a = atr_vals[i]

        if not en_posicion:
            if cond_entrada_vals[i] and not np.isnan(sr) and not np.isnan(a):
                entries.iloc[i] = True
                en_posicion = True
                max_close_desde_entrada = c
        else:
            if c > max_close_desde_entrada:
                max_close_desde_entrada = c

            salida_trailing = False
            if not np.isnan(a):
                salida_trailing = c < (max_close_desde_entrada - trail_atr * a)

            salida_tendencia = (not np.isnan(sr)) and (c < sr)

            if salida_trailing or salida_tendencia:
                exits.iloc[i] = True
                en_posicion = False
                max_close_desde_entrada = np.nan

    return entries, exits