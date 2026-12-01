import pandas as pd
import numpy as np

PARAM_SPACE = {
    "A": (5, 20, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "V": (30, 150, "int"),
    "hold_max": (5, 40, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, A, k_atr, n_atr, V, hold_max):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    atr = _atr(df, n_atr)

    # Desplazamiento acumulado en las últimas A barras (negativo = caída)
    displacement = close - close.shift(A)
    displacement_in_atr = displacement / atr

    # Volumen de tics pico dentro de las últimas A barras (incluye la actual)
    peak_volume_A = volume.rolling(A, min_periods=A).max()

    # Percentil 90 del volumen sobre las últimas V barras (usando solo datos pasados)
    vol_p90 = volume.rolling(V, min_periods=V).quantile(0.90)

    # ¿El pico de volumen de las últimas A barras superó el percentil 90 de V barras?
    peak_exceeds_p90 = peak_volume_A > vol_p90

    # Condición de agotamiento: volumen actual menor que el previo, y mínimo actual
    # por encima del mínimo previo (deja de hacer nuevo mínimo con menos actividad)
    volume_declining = volume < volume.shift(1)
    higher_low = low > low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["displacement_in_atr"] = displacement_in_atr
    out["peak_volume_A"] = peak_volume_A
    out["vol_p90"] = vol_p90
    out["peak_exceeds_p90"] = peak_exceeds_p90.astype(float)
    out["volume_declining"] = volume_declining.astype(float)
    out["higher_low"] = higher_low.astype(float)

    # Máximo de las A barras previas a la barra actual (para referencia de salida)
    out["high_ref_A"] = df["high"].shift(1).rolling(A, min_periods=A).max()

    return out


def generate_signals(df, A, k_atr, n_atr, V, hold_max):
    ind = indicators(df, A, k_atr, n_atr, V, hold_max)

    close = df["close"]
    low = df["low"]

    displacement_condition = ind["displacement_in_atr"] <= -k_atr
    exhaustion_volume = ind["peak_exceeds_p90"] > 0
    stall_condition = (ind["volume_declining"] > 0) & (ind["higher_low"] > 0)

    entry_signal = displacement_condition & exhaustion_volume & stall_condition
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_atr = np.nan
    target_level = np.nan

    close_vals = close.values
    low_vals = low.values
    entry_sig_vals = entry_signal.values
    high_ref_vals = ind["high_ref_A"].values
    atr_vals = ind["atr"].values

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_low = low_vals[i]
                entry_atr = atr_vals[i]
                target_level = high_ref_vals[i]
        else:
            bars_held = i - entry_idx
            stop_level = entry_low - 0.5 * entry_atr
            hit_target = (not np.isnan(target_level)) and (close_vals[i] > target_level)
            hit_stop = close_vals[i] < stop_level
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_atr = np.nan
                target_level = np.nan

    return entries, exits