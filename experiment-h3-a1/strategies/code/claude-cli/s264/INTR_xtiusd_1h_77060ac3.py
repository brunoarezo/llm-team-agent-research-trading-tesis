import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k_vol": (1.3, 3.5, "float"),
    "breakout_n": (3, 20, "int"),
    "k_rango_max": (1.2, 4.0, "float"),
    "hold_bars": (4, 10, "int"),
}


def indicators(df, vol_n, k_vol, breakout_n, k_rango_max, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    vol_media_prev = volume.shift(1).rolling(window=vol_n, min_periods=vol_n).mean()
    rango_medio_prev = true_range.shift(1).rolling(window=vol_n, min_periods=vol_n).mean()
    max_prev = high.shift(1).rolling(window=breakout_n, min_periods=breakout_n).max()

    umbral_volumen = vol_media_prev * k_vol
    umbral_rango = rango_medio_prev * k_rango_max

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["vol_media_prev"] = vol_media_prev
    out["rango_medio_prev"] = rango_medio_prev
    out["max_prev"] = max_prev
    out["umbral_volumen"] = umbral_volumen
    out["umbral_rango"] = umbral_rango
    out["ratio_volumen"] = volume / vol_media_prev
    out["ratio_rango"] = true_range / rango_medio_prev
    return out


def generate_signals(df, vol_n, k_vol, breakout_n, k_rango_max, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, vol_n, k_vol, breakout_n, k_rango_max, hold_bars)

    pico_actividad = volume > ind["umbral_volumen"]
    direccion_alcista = (close > open_) & (close > ind["max_prev"])
    rango_no_agotado = ind["true_range"] <= ind["umbral_rango"]

    condiciones_validas = (
        ind["vol_media_prev"].notna()
        & ind["rango_medio_prev"].notna()
        & ind["max_prev"].notna()
    )

    entries = pico_actividad & direccion_alcista & rango_no_agotado & condiciones_validas
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        entry_low = low_arr[i]
        salida_marcada = False
        limite_tiempo = min(i + hold_bars, n - 1)
        for j in range(i + 1, limite_tiempo + 1):
            if close_arr[j] < entry_low:
                exits.iloc[j] = True
                salida_marcada = True
                break
        if not salida_marcada and limite_tiempo > i:
            exits.iloc[limite_tiempo] = True

    return entries, exits