import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (30, 150, "int"),
    "n_retroceso": (10, 60, "int"),
    "n_atr": (5, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_tendencia, n_retroceso, n_atr, k_atr, hold_max):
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

    rolling_high = high.rolling(n_retroceso).max()
    # máximo de las n_retroceso barras ANTERIORES a la actual (excluye la barra en curso)
    rolling_high_prev = rolling_high.shift(1)

    dislocacion_atr = (rolling_high_prev - close) / atr

    out = pd.DataFrame(
        {
            "sma_tendencia": sma_tendencia,
            "atr": atr,
            "rolling_high_prev": rolling_high_prev,
            "dislocacion_atr": dislocacion_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_tendencia, n_retroceso, n_atr, k_atr, hold_max):
    close = df["close"]
    ind = indicators(df, n_tendencia, n_retroceso, n_atr, k_atr, hold_max)

    sma_tendencia = ind["sma_tendencia"]
    rolling_high_prev = ind["rolling_high_prev"]
    dislocacion_atr = ind["dislocacion_atr"]

    regimen_alcista = close > sma_tendencia
    dislocacion = dislocacion_atr >= k_atr

    entries_raw = (regimen_alcista & dislocacion).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    objetivo_recuperacion = np.nan
    barras_en_posicion = 0

    close_vals = close.values
    sma_vals = sma_tendencia.values
    rolling_high_vals = rolling_high_prev.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                objetivo_recuperacion = rolling_high_vals[i]
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False

            if not np.isnan(objetivo_recuperacion) and close_vals[i] > objetivo_recuperacion:
                salir = True

            if not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]:
                salir = True

            if barras_en_posicion >= hold_max:
                salir = True

            if salir:
                exits.iloc[i] = True
                in_position = False
                objetivo_recuperacion = np.nan
                barras_en_posicion = 0

    return entries, exits