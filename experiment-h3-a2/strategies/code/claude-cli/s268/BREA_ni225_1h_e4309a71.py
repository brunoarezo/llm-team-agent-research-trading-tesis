import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 30, "int"),
    "pct_comp": (0.05, 0.5, "float"),
    "n_donchian": (10, 60, "int"),
    "mult_tics": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_rango, pct_comp, n_donchian, mult_tics, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    rango_medio = rango.rolling(n_rango, min_periods=n_rango).mean()

    # Percentil móvil (trailing, sin lookahead) del rango medio sobre sus
    # últimas 500 lecturas, evaluado tal como estaba disponible en cada barra.
    umbral_comp = rango_medio.rolling(
        500, min_periods=max(n_rango * 2, 20)
    ).quantile(pct_comp)

    # Compresión "de la barra anterior": ambos valores desplazados una barra.
    rango_medio_prev = rango_medio.shift(1)
    umbral_comp_prev = umbral_comp.shift(1)
    compresion_activa = rango_medio_prev < umbral_comp_prev

    # Nivel de ruptura (máximo de las n_donchian barras previas, excluida la actual).
    donchian_max = high.rolling(n_donchian, min_periods=n_donchian).max()
    nivel_ruptura = donchian_max.shift(1)

    # Confirmación por volumen de tics: volumen actual vs media de las
    # n_donchian barras previas (excluida la actual).
    vol_media_prev = volume.rolling(n_donchian, min_periods=n_donchian).mean().shift(1)

    # Media móvil de close usada como salida por reversión.
    sma_close = close.rolling(n_donchian, min_periods=n_donchian).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_medio"] = rango_medio
    out["umbral_comp"] = umbral_comp
    out["compresion_activa"] = compresion_activa.astype(float)
    out["nivel_ruptura"] = nivel_ruptura
    out["vol_media_prev"] = vol_media_prev
    out["ratio_vol"] = volume / vol_media_prev
    out["sma_close"] = sma_close
    return out


def generate_signals(df, n_rango, pct_comp, n_donchian, mult_tics, hold_max):
    ind = indicators(df, n_rango, pct_comp, n_donchian, mult_tics, hold_max)
    close = df["close"]
    volume = df["volume"]

    compresion_activa = ind["compresion_activa"].fillna(0).astype(bool)
    nivel_ruptura = ind["nivel_ruptura"]
    vol_media_prev = ind["vol_media_prev"]
    sma_close = ind["sma_close"]

    cond_breakout = close > nivel_ruptura
    cond_breakout_filled = cond_breakout.fillna(False)
    cruce_arriba = cond_breakout_filled & (~cond_breakout_filled.shift(1).fillna(False))

    confirmacion_vol = volume >= (mult_tics * vol_media_prev)
    confirmacion_vol = confirmacion_vol.fillna(False)

    entradas_raw = (compresion_activa & cruce_arriba & confirmacion_vol).fillna(False)

    salida_media = (close < sma_close).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entradas_arr = entradas_raw.to_numpy()
    salida_media_arr = salida_media.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_media_arr[i] or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if (not en_posicion) and entradas_arr[i]:
            entries[i] = True
            en_posicion = True
            barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits