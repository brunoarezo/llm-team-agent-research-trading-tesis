import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_lookback": (10, 40, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_max": (4, 40, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, caida_lookback, z_entrada, vol_mult, hold_max, stop_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma = close.rolling(caida_lookback).mean()
    std = close.rolling(caida_lookback).std()
    banda_inferior = sma - z_entrada * std

    vol_sma96 = volume.rolling(96).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    bar_roja = close < open_

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["banda_inferior"] = banda_inferior
    out["vol_sma96"] = vol_sma96
    out["atr14"] = atr14
    out["bar_roja"] = bar_roja
    return out


def generate_signals(df, caida_lookback, z_entrada, vol_mult, hold_max, stop_atr):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, caida_lookback, z_entrada, vol_mult, hold_max, stop_atr)

    sma = ind["sma"]
    banda_inferior = ind["banda_inferior"]
    vol_sma96 = ind["vol_sma96"]
    atr14 = ind["atr14"]
    bar_roja = ind["bar_roja"]

    # Todas las condiciones se evalúan sobre barras cerradas: shift(1) antes de combinar.
    roja_1 = bar_roja.shift(1)
    roja_2 = bar_roja.shift(2)
    roja_3 = bar_roja.shift(3)
    tres_rojas = roja_1 & roja_2 & roja_3

    close_1 = close.shift(1)
    banda_inferior_1 = banda_inferior.shift(1)
    debajo_banda = close_1 < banda_inferior_1

    volume_1 = volume.shift(1)
    vol_sma96_1 = vol_sma96.shift(1)
    expansion_vol = volume_1 > (vol_mult * vol_sma96_1)

    entries = (tres_rojas & debajo_banda & expansion_vol).fillna(False)

    # --- Salidas ---
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    sma_arr = sma.to_numpy()
    atr_arr = atr14.to_numpy()

    for i in entry_idx:
        # Barra de entrada es la barra actual i (la señal se ejecuta en i,
        # basada en barras cerradas hasta i-1). El stop referencia el low de
        # la barra de entrada (la propia barra i, ya conocida al momento de
        # evaluar barras futuras).
        entry_low = low_arr[i]
        entry_atr = atr_arr[i]
        if np.isnan(entry_atr):
            entry_atr = 0.0
        stop_level = entry_low - stop_atr * entry_atr

        limite = min(i + hold_max, n - 1)
        salida_idx = None
        for j in range(i + 1, n + 1):
            if j >= n:
                break
            c = close_arr[j]
            media = sma_arr[j]
            # reversión a la media
            if not np.isnan(media) and c > media:
                salida_idx = j
                break
            # stop de protección
            if c < stop_level:
                salida_idx = j
                break
            # tiempo máximo
            if j >= limite:
                salida_idx = j
                break

        if salida_idx is not None:
            exits.iloc[salida_idx] = True

    return entries, exits