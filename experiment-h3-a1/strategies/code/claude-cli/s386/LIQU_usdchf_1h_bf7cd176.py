import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 40, "int"),
    "k_volumen": (1.2, 3.0, "float"),
    "hold_max": (3, 15, "int"),
    "buffer_atr": (0.1, 2.0, "float"),
    "atr_periodo": (7, 28, "int"),
}


def indicators(df, n_rango, k_volumen, hold_max, buffer_atr, atr_periodo):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    # Mínimo de las N barras previas (sin incluir la barra actual)
    min_low_prev = low.shift(1).rolling(n_rango).min()

    # Volumen promedio de las N barras previas (sin incluir la barra actual)
    vol_media_prev = volume.shift(1).rolling(n_rango).mean()

    # ATR(atr_periodo), usando solo datos hasta la barra actual
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_periodo).mean()

    # Posición del cierre dentro del rango de la barra
    rango_barra = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / rango_barra

    # Ratio de volumen respecto a la media previa
    ratio_volumen = volume / vol_media_prev

    out = pd.DataFrame(index=df.index)
    out["min_low_prev"] = min_low_prev
    out["vol_media_prev"] = vol_media_prev
    out["ratio_volumen"] = ratio_volumen
    out["atr"] = atr
    out["posicion_cierre"] = posicion_cierre
    out["barrido"] = (low < min_low_prev).astype(float)
    out["cierre_recuperado"] = (close > min_low_prev).astype(float)
    return out


def generate_signals(df, n_rango, k_volumen, hold_max, buffer_atr, atr_periodo):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, n_rango, k_volumen, hold_max, buffer_atr, atr_periodo)
    min_low_prev = ind["min_low_prev"]
    vol_media_prev = ind["vol_media_prev"]
    atr = ind["atr"]

    condicion_barrido = low < min_low_prev
    condicion_volumen = volume > (k_volumen * vol_media_prev)
    condicion_recuperado = close > min_low_prev
    condicion_mitad_superior = close > (low + 0.5 * (high - low))

    setup = (
        condicion_barrido
        & condicion_volumen
        & condicion_recuperado
        & condicion_mitad_superior
    )

    # La señal detectada en la barra t se opera en la apertura de t+1
    entries = setup.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    atr_vals = atr.to_numpy()
    entries_vals = entries.to_numpy()

    in_position = False
    entry_idx = -1
    nivel_previo = np.nan
    stop_nivel = np.nan
    barras_en_pos = 0

    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            barras_en_pos += 1
            salida = False

            if close_vals[i] >= nivel_previo:
                salida = True
            elif barras_en_pos >= hold_max:
                salida = True
            elif not np.isnan(stop_nivel) and close_vals[i] < stop_nivel:
                salida = True

            if salida:
                exits_vals[i] = True
                in_position = False

        if (not in_position) and entries_vals[i]:
            # La barra de señal es i-1 (t), la entrada ocurre en i (t+1)
            t = i - 1
            if t >= 0:
                in_position = True
                barras_en_pos = 0
                nivel_previo = close_vals[t - 1] if t - 1 >= 0 else close_vals[t]
                stop_nivel = low_vals[t] - buffer_atr * atr_vals[t]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits