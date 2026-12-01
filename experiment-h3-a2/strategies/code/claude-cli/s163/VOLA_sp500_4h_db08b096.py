import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (3, 15, "int"),
    "k_vol": (0.8, 2.5, "float"),
    "atr_n": (10, 50, "int"),
    "n_tendencia": (50, 200, "int"),
    "hold_max": (5, 40, "int"),
}


def _true_range(df):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_caida, k_vol, atr_n, n_tendencia, hold_max):
    n_caida = int(n_caida)
    atr_n = int(atr_n)
    n_tendencia = int(n_tendencia)
    hold_max = int(hold_max)

    close = df["close"]
    high = df["high"]

    tr = _true_range(df)

    # Rango medio reciente (ventana de capitulación)
    roll_range = tr.rolling(n_caida, min_periods=n_caida).mean()

    # ATR de referencia: volatilidad "normal" previa al tramo de caída,
    # desplazada n_caida barras hacia atrás para que NO se solape con la
    # propia ventana de capitulación (si se solaparan, la expansión nunca
    # superaría al umbral porque el ATR de referencia subiría junto con ella).
    atr_ref = tr.rolling(atr_n, min_periods=atr_n).mean().shift(n_caida)

    # Tendencia estructural (media larga)
    sma_trend = close.rolling(n_tendencia, min_periods=n_tendencia).mean()

    # Nivel de salida: máximo de las n_caida barras que preceden a la señal
    rolling_max_level = high.rolling(n_caida, min_periods=n_caida).max()

    cond_caida = (close < close.shift(n_caida)).astype(float)
    cond_expansion = (roll_range > (k_vol * atr_ref)).astype(float)
    cond_tendencia = (close > sma_trend).astype(float)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "roll_range_n_caida": roll_range,
            "atr_referencia": atr_ref,
            "sma_tendencia": sma_trend,
            "rolling_max_level": rolling_max_level,
            "cond_caida": cond_caida,
            "cond_expansion_vol": cond_expansion,
            "cond_tendencia_alcista": cond_tendencia,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_caida, k_vol, atr_n, n_tendencia, hold_max):
    n_caida = int(n_caida)
    atr_n = int(atr_n)
    n_tendencia = int(n_tendencia)
    hold_max = int(hold_max)

    close = df["close"]
    high = df["high"]

    tr = _true_range(df)

    roll_range = tr.rolling(n_caida, min_periods=n_caida).mean()
    atr_ref = tr.rolling(atr_n, min_periods=atr_n).mean().shift(n_caida)
    sma_trend = close.rolling(n_tendencia, min_periods=n_tendencia).mean()
    level_series = high.rolling(n_caida, min_periods=n_caida).max()

    cond_caida = close < close.shift(n_caida)
    cond_expansion = roll_range > (k_vol * atr_ref)
    cond_tendencia = close > sma_trend

    raw_signal = (cond_caida & cond_expansion & cond_tendencia).fillna(False)

    # La señal se evalúa con el cierre de la barra t; la entrada real ocurre
    # en la apertura de la barra siguiente -> desplazamos 1 barra hacia
    # adelante en el tiempo (causal, no anticipa nada).
    entry_signal = raw_signal.shift(1).fillna(False)
    level_at_entry = level_series.shift(1)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_sig_arr = entry_signal.to_numpy()
    level_arr = level_at_entry.to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    bars_held = 0
    current_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = (not np.isnan(current_level)) and (close_arr[i] > current_level)
            hit_timeout = bars_held >= hold_max
            if hit_target or hit_timeout:
                exits[i] = True
                in_position = False
                bars_held = 0
                current_level = np.nan
            continue

        if entry_sig_arr[i] and not np.isnan(level_arr[i]):
            entries[i] = True
            in_position = True
            bars_held = 0
            current_level = level_arr[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s