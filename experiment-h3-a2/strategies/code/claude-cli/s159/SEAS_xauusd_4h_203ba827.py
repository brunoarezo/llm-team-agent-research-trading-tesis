import pandas as pd
import numpy as np

PARAM_SPACE = {
    "bloque_overlap": (10, 13, "int"),
    "frac_rango": (0.2, 0.5, "float"),
    "ratio_tics": (0.8, 1.8, "float"),
    "n_ref": (10, 40, "int"),
    "n_lenta": (30, 120, "int"),
}

HOLD_BARS = 6


def _bloques_utc(idx, bloque_overlap):
    # Barras de 4h con inicio en 0,4,8,12,16,20 UTC. El bloque de
    # solapamiento Londres-Nueva York cae en la barra que inicia a las 12:00
    # UTC (12-16h), parametrizable dentro de las horas de inicio válidas.
    horas_inicio = np.array([0, 4, 8, 12, 16, 20])
    hora_objetivo = horas_inicio[np.argmin(np.abs(horas_inicio - bloque_overlap))]
    return idx.hour == hora_objetivo


def indicators(df, bloque_overlap, frac_rango, ratio_tics, n_ref, n_lenta):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    vol_mediana_ref = volume.rolling(n_ref, min_periods=n_ref).median()
    ratio_volumen = volume / vol_mediana_ref

    media_lenta = close.rolling(n_lenta, min_periods=n_lenta).mean()

    es_bloque_overlap = pd.Series(
        _bloques_utc(df.index, bloque_overlap), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["pos_en_rango"] = pos_en_rango
    out["ratio_volumen"] = ratio_volumen
    out["media_lenta"] = media_lenta
    out["es_bloque_overlap"] = es_bloque_overlap.astype(float)
    return out


def generate_signals(df, bloque_overlap, frac_rango, ratio_tics, n_ref, n_lenta):
    ind = indicators(df, bloque_overlap, frac_rango, ratio_tics, n_ref, n_lenta)
    close = df["close"]

    # Condiciones evaluadas sobre la barra PREVIA ya cerrada (shift(1)),
    # y la señal de entrada se emite en la barra ACTUAL, que es la que
    # abre el bloque de solapamiento.
    concesion_previa = ind["pos_en_rango"].shift(1) < frac_rango
    volumen_previo_alto = ind["ratio_volumen"].shift(1) >= ratio_tics
    tendencia_alcista = close > ind["media_lenta"]
    es_bloque_actual = ind["es_bloque_overlap"] > 0.5

    entries = (
        es_bloque_actual
        & concesion_previa
        & volumen_previo_alto
        & tendencia_alcista
    )
    entries = entries.fillna(False)

    # Salida por número fijo de barras tras la entrada.
    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_mask = np.zeros(n, dtype=bool)
    for i in entry_idx:
        j = i + HOLD_BARS
        if j < n:
            exit_mask[j] = True
        else:
            exit_mask[n - 1] = True

    exits = pd.Series(exit_mask, index=df.index)

    return entries, exits