import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "percentil": (10.0, 40.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "h_barras": (5, 40, "int"),
    "lookback_mult": (5, 15, "int"),
}


def indicators(df, n, percentil, vol_mult, h_barras, lookback_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_n = tr.rolling(window=n, min_periods=n).mean()

    ventana_larga = n * lookback_mult
    percentil_rolling = atr_n.rolling(window=ventana_larga, min_periods=ventana_larga).apply(
        lambda x: np.nanpercentile(x, percentil), raw=True
    )

    compresion = atr_n < percentil_rolling

    max_n_prev = high.rolling(window=n, min_periods=n).max().shift(1)
    min_half_n_prev = low.rolling(window=max(1, n // 2), min_periods=max(1, n // 2)).min().shift(1)

    vol_media_n = volume.rolling(window=n, min_periods=n).mean().shift(1)
    vol_expansion = volume / vol_media_n

    ruptura = (close > max_n_prev) & compresion.shift(1).fillna(False).astype(bool)

    out = pd.DataFrame(index=df.index)
    out["atr_n"] = atr_n
    out["percentil_rolling"] = percentil_rolling
    out["compresion"] = compresion
    out["max_n_prev"] = max_n_prev
    out["min_half_n_prev"] = min_half_n_prev
    out["vol_media_n"] = vol_media_n
    out["vol_expansion"] = vol_expansion
    out["ruptura"] = ruptura

    return out


def generate_signals(df, n, percentil, vol_mult, h_barras, lookback_mult):
    ind = indicators(df, n, percentil, vol_mult, h_barras, lookback_mult)

    close = df["close"]
    high = df["high"]

    entradas = ind["ruptura"] & (ind["vol_expansion"] > vol_mult)
    entradas = entradas.fillna(False)

    n_filas = len(df)
    salidas = pd.Series(False, index=df.index)

    max_ruptura_actual = None
    min_half_n_al_entrar = None
    barras_desde_entrada = None
    en_posicion = False

    idx = df.index
    for i in range(n_filas):
        if en_posicion:
            barras_desde_entrada += 1

            fallo_continuacion = False
            if barras_desde_entrada <= 2:
                if close.iloc[i] <= max_ruptura_actual and high.iloc[i] <= max_ruptura_actual:
                    if barras_desde_entrada == 2:
                        fallo_continuacion = True
                else:
                    fallo_continuacion = False

            stop_estructural = (
                not pd.isna(min_half_n_al_entrar) and close.iloc[i] < min_half_n_al_entrar
            )
            tiempo_agotado = barras_desde_entrada >= h_barras

            if fallo_continuacion or stop_estructural or tiempo_agotado:
                salidas.iloc[i] = True
                en_posicion = False
                max_ruptura_actual = None
                min_half_n_al_entrar = None
                barras_desde_entrada = None

        if (not en_posicion) and bool(entradas.iloc[i]):
            en_posicion = True
            max_ruptura_actual = close.iloc[i]
            min_half_n_al_entrar = ind["min_half_n_prev"].iloc[i]
            barras_desde_entrada = 0

    return entradas, salidas