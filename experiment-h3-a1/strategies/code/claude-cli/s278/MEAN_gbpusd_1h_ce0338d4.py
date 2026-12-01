import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_range": (10, 40, "int"),
    "frac_recompra": (0.5, 0.9, "float"),
    "vol_mult": (0.8, 1.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_range, frac_recompra, vol_mult, hold_max):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    min_prev = low.shift(1).rolling(window=n_range, min_periods=n_range).min()
    max_prev = high.shift(1).rolling(window=n_range, min_periods=n_range).max()
    vol_median_prev = volume.shift(1).rolling(window=n_range, min_periods=n_range).median()

    rango_barra = (high - low).replace(0.0, np.nan)
    pos_cierre = (close - low) / rango_barra

    barrido = (low < min_prev).astype(float)
    recompra = (close > min_prev).astype(float)
    posicion_alta = (pos_cierre > frac_recompra).astype(float)
    volumen_alto = (volume > (vol_median_prev * vol_mult)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["min_prev"] = min_prev
    out["max_prev"] = max_prev
    out["vol_median_prev"] = vol_median_prev
    out["pos_cierre"] = pos_cierre
    out["barrido"] = barrido
    out["recompra"] = recompra
    out["posicion_alta"] = posicion_alta
    out["volumen_alto"] = volumen_alto

    return out


def generate_signals(df, n_range, frac_recompra, vol_mult, hold_max):
    ind = indicators(df, n_range, frac_recompra, vol_mult, hold_max)

    condicion_entrada = (
        (ind["barrido"] > 0)
        & (ind["recompra"] > 0)
        & (ind["posicion_alta"] > 0)
        & (ind["volumen_alto"] > 0)
        & ind["min_prev"].notna()
        & ind["max_prev"].notna()
        & ind["vol_median_prev"].notna()
    )

    entries = condicion_entrada.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    max_prev_arr = ind["max_prev"].to_numpy()
    close_arr = df["close"].to_numpy()
    entries_arr = entries.to_numpy()

    in_pos = False
    barras_en_pos = 0
    max_prev_objetivo = np.nan

    for i in range(n):
        if in_pos:
            barras_en_pos += 1
            salida_por_objetivo = (
                not np.isnan(max_prev_objetivo) and close_arr[i] > max_prev_objetivo
            )
            salida_por_tiempo = barras_en_pos >= hold_max
            if salida_por_objetivo or salida_por_tiempo:
                exits.iloc[i] = True
                in_pos = False
                barras_en_pos = 0
                max_prev_objetivo = np.nan
                continue

        if not in_pos and entries_arr[i]:
            in_pos = True
            barras_en_pos = 0
            max_prev_objetivo = max_prev_arr[i]

    return entries, exits