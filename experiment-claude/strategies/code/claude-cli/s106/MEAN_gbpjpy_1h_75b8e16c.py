import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (250, 750, "int"),
    "n_atr": (5, 30, "int"),
    "k": (3, 15, "int"),
    "u": (1.0, 4.0, "float"),
    "sl_atr": (1.5, 5.0, "float"),
}


def indicators(df, n_tendencia, n_atr, k, u, sl_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(n_tendencia).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    close_k = close.shift(k)
    d = (close - close_k) / atr.replace(0, np.nan)

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    hora = df.index.hour
    en_rollover = (hora >= 21) & (hora < 23)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["atr"] = atr
    out["d"] = d
    out["pos_en_rango"] = pos_en_rango
    out["en_rollover"] = en_rollover
    out["close_k"] = close_k
    return out


def generate_signals(df, n_tendencia, n_atr, k, u, sl_atr):
    close = df["close"]
    ind = indicators(df, n_tendencia, n_atr, k, u, sl_atr)

    tendencia_alcista = close > ind["sma_tendencia"]
    caida_extrema = ind["d"] < -u
    absorcion = ind["pos_en_rango"] > 0.5
    fuera_rollover = ~ind["en_rollover"]

    validos = (
        ind["sma_tendencia"].notna()
        & ind["atr"].notna()
        & ind["d"].notna()
        & ind["pos_en_rango"].notna()
    )

    entries = (
        tendencia_alcista
        & caida_extrema
        & absorcion
        & fuera_rollover
        & validos
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    hold_max = int(round(2 * k)) + 20  # ventana amplia atada a k, no un parámetro nuevo
    en_posicion = False
    barra_entrada = -1
    close_ref = np.nan  # close de la barra previa a la entrada
    close_entrada = np.nan
    atr_entrada = np.nan

    close_vals = close.values
    atr_vals = ind["atr"].values
    entries_vals = entries.values

    for i in range(n):
        if not en_posicion:
            if entries_vals[i]:
                en_posicion = True
                barra_entrada = i
                close_ref = close_vals[i - 1] if i - 1 >= 0 else np.nan
                close_entrada = close_vals[i]
                atr_entrada = atr_vals[i]
        else:
            barras_transcurridas = i - barra_entrada
            recuperado = (
                not np.isnan(close_ref) and close_vals[i] > close_ref
            )
            stop_tocado = (
                not np.isnan(atr_entrada)
                and close_vals[i] < close_entrada - sl_atr * atr_entrada
            )
            tiempo_agotado = barras_transcurridas >= hold_max

            if recuperado or stop_tocado or tiempo_agotado:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                close_ref = np.nan
                close_entrada = np.nan
                atr_entrada = np.nan

    return entries, exits