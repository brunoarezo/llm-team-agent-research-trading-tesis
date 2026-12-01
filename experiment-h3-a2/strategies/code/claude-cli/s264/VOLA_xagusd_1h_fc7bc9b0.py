import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 50, "int"),
    "k_rango": (1.3, 4.0, "float"),
    "k_vol": (1.0, 3.0, "float"),
    "close_pos": (0.35, 0.75, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, n_atr, k_rango, k_vol, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low

    # Medias y mínimo calculados sobre las n_atr barras PREVIAS (excluyendo la
    # barra actual) para no contaminar el umbral con la propia barra atípica
    # y para no usar información futura.
    avg_rango = rango.shift(1).rolling(n_atr).mean()
    avg_volume = volume.shift(1).rolling(n_atr).mean()
    prior_min_low = low.shift(1).rolling(n_atr).min()

    rango_safe = rango.replace(0.0, np.nan)
    close_frac = (close - low) / rango_safe

    cond_rango = rango > (k_rango * avg_rango)
    cond_low = low < prior_min_low
    cond_cierre = close > (low + close_pos * rango)
    cond_volume = volume > (k_vol * avg_volume)

    capitulacion = (cond_rango & cond_low & cond_cierre & cond_volume).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["avg_rango"] = avg_rango
    out["prior_min_low"] = prior_min_low
    out["close_frac"] = close_frac
    out["avg_volume"] = avg_volume
    out["capitulacion_signal"] = capitulacion.astype(bool)
    return out


def generate_signals(df, n_atr, k_rango, k_vol, close_pos, hold_bars):
    ind = indicators(df, n_atr, k_rango, k_vol, close_pos, hold_bars)
    raw = ind["capitulacion_signal"].to_numpy(dtype=bool)

    n = len(df)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    bars_held = 0
    ref_high = np.nan
    ref_low = np.nan

    entry_pending = False
    pending_high = np.nan
    pending_low = np.nan

    for i in range(n):
        just_entered = False

        # Entrada en la apertura de la barra siguiente a la señal (t+1).
        if entry_pending and not in_pos:
            entries[i] = True
            in_pos = True
            bars_held = 0
            ref_high = pending_high
            ref_low = pending_low
            just_entered = True
        entry_pending = False

        # Evaluación de salida sobre barras cerradas, a partir de la barra
        # siguiente a la de entrada.
        if in_pos and not just_entered:
            bars_held += 1
            if (close[i] > ref_high) or (close[i] < ref_low) or (bars_held >= hold_bars):
                exits[i] = True
                in_pos = False

        # Señal detectada en el cierre de la barra actual: entrada programada
        # para la apertura de la siguiente.
        if raw[i] and not in_pos:
            entry_pending = True
            pending_high = high[i]
            pending_low = low[i]

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)
    return entries, exits