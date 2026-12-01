import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_comp": (3, 20, "int"),      # ventana de barras recientes para medir el rango verdadero (compresion)
    "n_hist": (20, 100, "int"),    # ventana historica sobre la que se calcula el percentil de compresion
    "p_comp": (5.0, 40.0, "float"),# percentil inferior que define "compresion sostenida"
    "v_mult": (1.0, 3.0, "float"), # multiplo de volumen medio que confirma expansion de tics
    "h_hold": (2, 20, "int"),      # numero de barras que se mantiene la posicion como maximo
}


def indicators(df, n_comp, n_hist, p_comp, v_mult, h_hold):
    """
    Devuelve los valores continuos intermedios usados por la estrategia.
    Todo se calcula con informacion disponible hasta la barra actual
    (nunca datos futuros).
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # Rango verdadero de cada barra (solo usa datos de la barra actual y el cierre previo)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR "de compresion": media del rango verdadero de las n_comp barras
    # INMEDIATAMENTE PREVIAS a la actual (shift(1) antes del rolling), para
    # que la propia barra de ruptura (que es expansiva) no contamine la
    # medida de compresion.
    atr_n = tr.shift(1).rolling(window=n_comp, min_periods=n_comp).mean()

    # Percentil (0-100) del ATR de compresion actual dentro de su propia
    # distribucion de las n_hist barras previas. Cada valor de atr_n solo
    # depende de datos hasta la barra anterior, asi que este calculo es
    # causal por construccion (no hace falta desplazarlo de nuevo).
    def _pct_rank(x):
        current = x[-1]
        if np.isnan(current):
            return np.nan
        valid = x[~np.isnan(x)]
        if valid.size == 0:
            return np.nan
        return float((valid <= current).sum()) / float(valid.size) * 100.0

    atr_percentile = atr_n.rolling(window=n_hist, min_periods=n_hist).apply(
        _pct_rank, raw=True
    )

    # Nivel de ruptura: maximo de los n_comp maximos previos (excluye la
    # barra actual).
    breakout_level = high.shift(1).rolling(window=n_comp, min_periods=n_comp).max()

    # Media de volumen de las n_hist barras previas (excluye la barra actual)
    volume_ma = volume.shift(1).rolling(window=n_hist, min_periods=n_hist).mean()
    volume_ratio = volume / volume_ma.replace(0.0, np.nan)

    # Punto medio del rango de cada barra (se usara como stop una vez que
    # esa barra sea identificada como barra de ruptura)
    range_mid = (high + low) / 2.0

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_n": atr_n,
            "atr_percentile": atr_percentile,
            "breakout_level": breakout_level,
            "volume_ma": volume_ma,
            "volume_ratio": volume_ratio,
            "range_mid": range_mid,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_comp, n_hist, p_comp, v_mult, h_hold):
    """
    Devuelve (entries, exits) como Series booleanas alineadas con df.
    """
    ind = indicators(df, n_comp, n_hist, p_comp, v_mult, h_hold)
    close = df["close"]

    compression = ind["atr_percentile"] <= p_comp
    breakout = close > ind["breakout_level"]
    vol_expansion = ind["volume_ratio"] > v_mult

    # Senal detectada al CIERRE de la barra (todas las condiciones usan
    # solo datos hasta la barra actual)
    signal_raw = (compression & breakout & vol_expansion).fillna(False).astype(bool)

    # La entrada real ocurre en la apertura de la barra siguiente.
    # OJO: Series.shift() sobre un dtype bool introduce NaN en la primera
    # posicion y sube el dtype a "object" -- por eso se fuerza de nuevo a
    # bool con fillna + astype tras el shift.
    entries = signal_raw.shift(1).fillna(False).astype(bool)

    # Punto medio de la barra de ruptura (bar i), alineado con la barra de
    # entrada (bar i+1) mediante el mismo shift.
    range_mid_at_entry = ind["range_mid"].shift(1)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index, dtype=bool)

    in_position = False
    bars_held = 0
    stop_mid = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    mid_arr = range_mid_at_entry.to_numpy()
    exits_arr = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            time_exit = bars_held >= h_hold
            stop_exit = (not np.isnan(stop_mid)) and (close_arr[i] < stop_mid)
            if time_exit or stop_exit:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                stop_mid = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_held = 0
            stop_mid = mid_arr[i]

    exits = pd.Series(exits_arr, index=df.index, dtype=bool)

    return entries, exits