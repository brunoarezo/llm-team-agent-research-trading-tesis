import numpy as np
import pandas as pd

PARAM_SPACE = {
    "donchian_n": (10, 80, "int"),   # longitud del canal Donchian de ruptura (entrada)
    "vol_n": (5, 40, "int"),         # ventana de la SMA de volumen de tics
    "k_vol": (0.5, 3.0, "float"),    # multiplicador de expansion de volumen exigido
    "salida_n": (5, 40, "int"),      # longitud del canal Donchian inferior (salida)
    "hold_max": (10, 150, "int"),    # numero maximo de barras en posicion
}


def indicators(df, donchian_n, vol_n, k_vol, salida_n, hold_max):
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Maximo de las donchian_n barras PREVIAS (excluye la barra actual).
    donchian_high_entry = high.rolling(window=donchian_n).max().shift(1)

    # Minimo de las salida_n barras PREVIAS (excluye la barra actual), canal de salida.
    donchian_low_exit = low.rolling(window=salida_n).min().shift(1)

    # SMA de volumen de tics, evaluada en t-1 (evita usar el volumen de la barra actual).
    vol_sma = volume.rolling(window=vol_n).mean()
    vol_sma_prev = vol_sma.shift(1)

    volume_ratio = volume / vol_sma_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_sma_prev"] = vol_sma_prev
    out["volume_ratio"] = volume_ratio
    return out


def generate_signals(df, donchian_n, vol_n, k_vol, salida_n, hold_max):
    ind = indicators(df, donchian_n, vol_n, k_vol, salida_n, hold_max)
    close = df["close"]
    volume = df["volume"]

    raw_entry = (close > ind["donchian_high_entry"]) & (
        volume > k_vol * ind["vol_sma_prev"]
    )
    raw_exit_channel = close < ind["donchian_low_exit"]

    raw_entry = raw_entry.fillna(False).to_numpy()
    raw_exit_channel = raw_exit_channel.fillna(False).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if raw_exit_channel[i] or bars_since_entry >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits