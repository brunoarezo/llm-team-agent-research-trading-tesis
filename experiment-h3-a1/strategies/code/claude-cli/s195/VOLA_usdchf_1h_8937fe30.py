import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),        # ventana de la media movil del rango (proxy de ATR)
    "k_rango": (1.0, 3.0, "float"), # multiplicador para calificar el rango de la barra t-1 como "extremo"
    "vol_n": (5, 30, "int"),        # ventana de la media movil de volumen (tics) para medir actividad
    "frac_bajo": (0.1, 0.4, "float"),  # fraccion del rango propio en la que debe cerrar la barra t-1
    "hold_max": (3, 50, "int"),     # barras maximas en posicion antes de salir por tiempo
}


def indicators(df, atr_n, k_rango, vol_n, frac_bajo, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango_barra = high - low
    atr = rango_barra.rolling(atr_n, min_periods=atr_n).mean()
    rango_ratio = rango_barra / atr

    rango_no_cero = rango_barra.replace(0.0, np.nan)
    close_pos_frac = (close - low) / rango_no_cero

    vol_ma = volume.rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = volume / vol_ma

    extreme_threshold = k_rango * atr
    close_pos_gap = close_pos_frac - frac_bajo  # negativo => cerro en la parte baja del rango

    out = pd.DataFrame(
        {
            "rango_barra": rango_barra,
            "atr": atr,
            "rango_ratio": rango_ratio,
            "extreme_threshold": extreme_threshold,
            "close_pos_frac": close_pos_frac,
            "close_pos_gap": close_pos_gap,
            "vol_ma": vol_ma,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k_rango, vol_n, frac_bajo, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango_barra = high - low
    atr = rango_barra.rolling(atr_n, min_periods=atr_n).mean()

    rango_no_cero = rango_barra.replace(0.0, np.nan)
    close_pos_frac = (close - low) / rango_no_cero

    vol_ma = volume.rolling(vol_n, min_periods=vol_n).mean()

    # Condicion A: propiedad de una barra dada (se evaluara desplazada 1 para
    # referirse a la barra t-1 respecto al momento de decision t).
    cond_a_propiedad = (close_pos_frac < frac_bajo) & (rango_barra > k_rango * atr)
    cond_a_propiedad = cond_a_propiedad.fillna(False)

    # Condicion B: actividad de tics de la barra t por debajo de su propia
    # media movil historica (sin usar datos futuros, rolling es siempre trailing).
    cond_b_propiedad = (volume < vol_ma).fillna(False)

    # Decision evaluada al cierre de la barra t: A se cumplio en t-1, B se
    # cumple en t. Ambas sobre barras ya cerradas.
    decision_t = cond_a_propiedad.shift(1).fillna(False) & cond_b_propiedad

    # La entrada se ejecuta al abrir la barra t+1.
    entry_signal = decision_t.shift(1).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_signal_arr = entry_signal.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    entry_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_arr[i] > entry_high or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                entry_high = np.nan
                bars_held = 0

        if not in_position and entry_signal_arr[i]:
            entries[i] = True
            in_position = True
            entry_high = high_arr[i]
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits