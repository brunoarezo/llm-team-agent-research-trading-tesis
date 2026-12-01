import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (10, 60, "int"),
    "n_lenta": (40, 150, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
    "n_pendiente": (5, 30, "int"),
}


def indicators(df, n_tendencia, n_lenta, k_atr, hold_max, n_pendiente):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_tendencia = close.rolling(n_tendencia).mean()
    ma_lenta = close.rolling(n_lenta).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_tendencia = tr.rolling(n_tendencia).mean()

    pendiente_lenta = ma_lenta - ma_lenta.shift(n_pendiente)

    umbral_entrada = ma_tendencia - k_atr * atr_tendencia

    out = pd.DataFrame(index=df.index)
    out["ma_tendencia"] = ma_tendencia
    out["ma_lenta"] = ma_lenta
    out["atr_tendencia"] = atr_tendencia
    out["pendiente_lenta"] = pendiente_lenta
    out["umbral_entrada"] = umbral_entrada
    return out


def generate_signals(df, n_tendencia, n_lenta, k_atr, hold_max, n_pendiente):
    close = df["close"]
    ind = indicators(df, n_tendencia, n_lenta, k_atr, hold_max, n_pendiente)

    deriva_activa = ind["ma_tendencia"] > ind["ma_lenta"]
    pendiente_positiva = ind["pendiente_lenta"] > 0
    retroceso = close < ind["umbral_entrada"]

    condiciones_validas = (
        ind["ma_tendencia"].notna()
        & ind["ma_lenta"].notna()
        & ind["atr_tendencia"].notna()
        & ind["pendiente_lenta"].notna()
    )

    entries_raw = deriva_activa & pendiente_positiva & retroceso & condiciones_validas

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    close_vals = close.values
    ma_tendencia_vals = ind["ma_tendencia"].values
    ma_lenta_vals = ind["ma_lenta"].values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not en_posicion:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_recuperacion = (
                not np.isnan(ma_tendencia_vals[i]) and close_vals[i] > ma_tendencia_vals[i]
            )
            salir_por_rotura = (
                not np.isnan(ma_lenta_vals[i]) and close_vals[i] < ma_lenta_vals[i]
            )
            salir_por_tiempo = barras_en_posicion >= hold_max

            if salir_por_recuperacion or salir_por_rotura or salir_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits