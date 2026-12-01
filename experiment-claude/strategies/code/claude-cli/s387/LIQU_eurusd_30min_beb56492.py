import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 60, "int"),
    "k_banda": (1.0, 3.5, "float"),
    "mult_tics": (1.0, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, ventana, k_banda, mult_tics, hold_bars):
    media = df["close"].rolling(ventana, min_periods=ventana).mean()
    desv = df["close"].rolling(ventana, min_periods=ventana).std()
    banda_inf = media - k_banda * desv
    mitad_camino = media - 0.5 * k_banda * desv
    vol_media = df["volume"].rolling(20, min_periods=20).mean().shift(1)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desv"] = desv
    out["banda_inf"] = banda_inf
    out["mitad_camino"] = mitad_camino
    out["vol_media_prev"] = vol_media
    out["vol_ratio"] = df["volume"] / vol_media
    return out


def generate_signals(df, ventana, k_banda, mult_tics, hold_bars):
    ind = indicators(df, ventana, k_banda, mult_tics, hold_bars)

    cond_extension = df["low"] < ind["banda_inf"]
    cond_reabsorcion = df["close"] > ind["mitad_camino"]
    cond_volumen = df["volume"] > mult_tics * ind["vol_media_prev"]

    senal = cond_extension & cond_reabsorcion & cond_volumen
    senal = senal.fillna(False)

    # Entrada en la apertura siguiente: la señal se calcula con la barra
    # cerrada y se desplaza una barra para marcar la entrada real.
    entries = senal.shift(1).fillna(False).astype(bool)

    # Low de la barra señal (para la condición de stop), alineado con la
    # barra de entrada.
    low_senal = df["low"].shift(1)
    media_actual = ind["media"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    stop_low = np.nan

    entry_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    media_arr = media_actual.to_numpy()
    low_senal_arr = low_senal.to_numpy()
    exit_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position and entry_arr[i]:
            in_position = True
            bars_in_trade = 0
            stop_low = low_senal_arr[i]
            continue

        if in_position:
            bars_in_trade += 1
            salir = False

            if not np.isnan(media_arr[i]) and close_arr[i] >= media_arr[i]:
                salir = True
            elif bars_in_trade >= hold_bars:
                salir = True
            elif not np.isnan(stop_low) and close_arr[i] < stop_low:
                salir = True

            if salir:
                exit_arr[i] = True
                in_position = False
                bars_in_trade = 0
                stop_low = np.nan

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits