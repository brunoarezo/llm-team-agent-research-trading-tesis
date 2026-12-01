import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),        # ventana para la media de rango y el ATR
    "vol_k": (1.2, 4.0, "float"),   # multiplicador de expansion de rango extrema
    "target_k": (0.5, 4.0, "float"),# objetivo de salida en multiplos de ATR
    "hold_max": (5, 60, "int"),     # barras maximas en posicion
}


def indicators(df, vol_n, vol_k, target_k, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low

    # Media movil del rango, calculada con barras ANTERIORES a la barra evaluada
    # (shift(1) evita incluir la propia barra de expansion en su referencia historica).
    avg_range_prior = rng.rolling(window=vol_n, min_periods=vol_n).mean().shift(1)

    # Ratio de expansion: cuanto excede el rango de la barra a su media historica previa.
    expansion_ratio = rng / avg_range_prior.replace(0, np.nan)

    # Posicion del cierre dentro de su propio rango (0 = minimo, 1 = maximo).
    close_pos = (close - low) / rng.replace(0, np.nan)

    # ATR clasico (Wilder simplificado con media movil simple) sobre vol_n barras,
    # usando solo datos hasta la barra actual (cerrada).
    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(window=vol_n, min_periods=vol_n).mean()

    volume_prev = volume.shift(1)
    volume_exhaustion_ratio = volume / volume_prev.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["avg_range_prior"] = avg_range_prior
    out["expansion_ratio"] = expansion_ratio
    out["close_pos"] = close_pos
    out["atr"] = atr
    out["volume_prev"] = volume_prev
    out["volume_exhaustion_ratio"] = volume_exhaustion_ratio
    return out


def generate_signals(df, vol_n, vol_k, target_k, hold_max):
    ind = indicators(df, vol_n, vol_k, target_k, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    volume = df["volume"].to_numpy()

    rng = ind["range"].to_numpy()
    avg_range_prior = ind["avg_range_prior"].to_numpy()
    close_pos = ind["close_pos"].to_numpy()
    atr = ind["atr"].to_numpy()

    in_position = False
    entry_price = np.nan
    atr_entry = np.nan
    invalidation_level = np.nan
    bars_held = 0

    for t in range(n):
        if in_position:
            bars_held += 1

            hit_target = (not np.isnan(atr_entry)) and (
                close[t] >= entry_price + target_k * atr_entry
            )
            hit_invalidation = close[t] < invalidation_level
            hit_hold_max = bars_held >= hold_max

            if hit_target or hit_invalidation or hit_hold_max:
                exits.iat[t] = True
                in_position = False
                entry_price = np.nan
                atr_entry = np.nan
                invalidation_level = np.nan
                bars_held = 0
            # mientras hay una posicion abierta no se evaluan nuevas entradas
            continue

        if t < 1:
            continue

        # --- condiciones evaluadas al cierre de la barra actual (t) ---
        # 1) la barra anterior (t-1, "barra de expansion") tuvo un rango
        #    extremo respecto a su media historica previa.
        expansion_prev = False
        if not np.isnan(avg_range_prior[t - 1]) and avg_range_prior[t - 1] > 0:
            expansion_prev = rng[t - 1] > vol_k * avg_range_prior[t - 1]

        # 2) el cierre de esa barra anterior quedo en el cuartil inferior
        #    de su propio rango.
        low_quartile_prev = False
        if not np.isnan(close_pos[t - 1]):
            low_quartile_prev = close_pos[t - 1] <= 0.25

        # 3) el volumen de la barra actual (ya cerrada) es menor que el de la
        #    barra de expansion: agotamiento de actividad.
        volume_exhaustion = volume[t] < volume[t - 1]

        atr_ok = not np.isnan(atr[t])

        if expansion_prev and low_quartile_prev and volume_exhaustion and atr_ok:
            entries.iat[t] = True
            in_position = True
            entry_price = close[t]
            atr_entry = atr[t]
            invalidation_level = low[t - 1]
            bars_held = 0

    return entries, exits