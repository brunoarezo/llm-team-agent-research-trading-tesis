import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (5, 30, "int"),
    "n_lenta": (60, 200, "int"),
    "k_subidas": (3, 5, "int"),
    "k_bajadas": (2, 4, "int"),
}


def indicators(df, n_rapida, n_lenta, k_subidas, k_bajadas):
    sma_rapida = df["close"].rolling(window=n_rapida).mean()
    sma_lenta = df["close"].rolling(window=n_lenta).mean()

    diff_rapida = sma_rapida.diff()

    subiendo = diff_rapida > 0
    bajando = diff_rapida < 0

    racha_subidas = subiendo.rolling(window=k_subidas).sum()
    racha_bajadas = bajando.rolling(window=k_bajadas).sum()

    # ATR(14) para el stop duro
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["diff_rapida"] = diff_rapida
    out["racha_subidas"] = racha_subidas
    out["racha_bajadas"] = racha_bajadas
    out["atr14"] = atr14
    return out


def generate_signals(df, n_rapida, n_lenta, k_subidas, k_bajadas):
    ind = indicators(df, n_rapida, n_lenta, k_subidas, k_bajadas)

    sma_rapida = ind["sma_rapida"]
    sma_lenta = ind["sma_lenta"]
    racha_subidas = ind["racha_subidas"]
    racha_bajadas = ind["racha_bajadas"]
    atr14 = ind["atr14"]

    sobre_lenta = sma_rapida > sma_lenta
    subida_completa = racha_subidas >= k_subidas
    bajada_completa = racha_bajadas >= k_bajadas

    # Evitar entrar en la barra de las 00:00 del broker
    no_medianoche = df.index.hour != 0

    senal_entrada_cruda = sobre_lenta & subida_completa & no_medianoche
    senal_salida_giro = bajada_completa

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    atr_entrada = np.nan
    enfriamiento = False  # True si la barra anterior fue una salida

    sc = senal_entrada_cruda.to_numpy()
    sg = senal_salida_giro.to_numpy()
    close_vals = df["close"].to_numpy()
    atr_vals = atr14.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            stop_duro = False
            if not np.isnan(atr_entrada) and not np.isnan(precio_entrada):
                stop_duro = close_vals[i] < (precio_entrada - 2.5 * atr_entrada)

            if sg[i] or stop_duro:
                exits_arr[i] = True
                en_posicion = False
                precio_entrada = np.nan
                atr_entrada = np.nan
                enfriamiento = True
                continue
            enfriamiento = False
        else:
            if enfriamiento:
                # no se puede abrir en la barra inmediatamente posterior a una salida
                enfriamiento = False
                continue
            if sc[i]:
                entries_arr[i] = True
                en_posicion = True
                precio_entrada = close_vals[i]
                atr_entrada = atr_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits