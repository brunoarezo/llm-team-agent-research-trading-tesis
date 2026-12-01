import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 40, "int"),
    "k_exp": (1.2, 2.5, "float"),
    "cierre_cuartil": (0.15, 0.4, "float"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, n_atr, k_exp, cierre_cuartil, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    true_range = high - low
    media_range = true_range.rolling(n_atr).mean().shift(1)

    rango_max_n = true_range.rolling(n_atr).max()
    es_max_reciente = true_range >= rango_max_n

    pos_cierre = (close - low) / (high - low).replace(0, np.nan)

    pico_expansion = true_range > (k_exp * media_range)
    cierre_comprimido_abajo = pos_cierre < cierre_cuartil

    punto_medio = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["media_range_prev"] = media_range
    out["rango_max_n"] = rango_max_n
    out["es_max_reciente"] = es_max_reciente.astype(float)
    out["pos_cierre"] = pos_cierre
    out["pico_expansion"] = pico_expansion.astype(float)
    out["cierre_comprimido_abajo"] = cierre_comprimido_abajo.astype(float)
    out["punto_medio"] = punto_medio

    return out


def generate_signals(df, n_atr, k_exp, cierre_cuartil, hold_max):
    ind = indicators(df, n_atr, k_exp, cierre_cuartil, hold_max)

    condicion_setup = (
        (ind["pico_expansion"] > 0)
        & (ind["cierre_comprimido_abajo"] > 0)
        & (ind["es_max_reciente"] > 0)
    )

    # Entrada en la apertura de la barra siguiente al patrón (t+1)
    entries = condicion_setup.shift(1).fillna(False).astype(bool)

    punto_medio_objetivo = ind["punto_medio"].shift(1)

    close = df["close"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    objetivo_actual = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    objetivo_arr = punto_medio_objetivo.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            alcanzo_objetivo = (
                not np.isnan(objetivo_actual) and close_arr[i] >= objetivo_actual
            )
            cumplio_hold_max = barras_en_posicion >= hold_max
            if alcanzo_objetivo or cumplio_hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                objetivo_actual = np.nan

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0
            objetivo_actual = objetivo_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits