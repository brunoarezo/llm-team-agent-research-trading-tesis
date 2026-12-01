import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q_lo": (0.05, 0.50, "float"),
    "f_tgt": (0.3, 1.5, "float"),
    "m_trail": (2, 15, "int"),
    "hold_mult": (1, 6, "int"),
}


def indicators(df, q_lo, f_tgt, m_trail, hold_mult):
    hour = pd.Series(df.index.hour, index=df.index)

    rng = (df["high"] - df["low"]).replace(0.0, np.nan)

    # Posicion del cierre dentro de su propio rango (bar de entrada candidata)
    close_pos = (df["close"] - df["low"]) / rng

    # Condicion binaria de "manana no bajista": close(hora16) vs close(hora12)
    # En una serie 4h sin huecos, hora16 es la barra inmediatamente anterior
    # a hora20, y hora12 es dos barras antes. Ambos shifts son estrictamente
    # causales (solo miran hacia atras), nunca hacia el futuro.
    close_h16 = df["close"].shift(1)
    close_h12 = df["close"].shift(2)
    morning_diff = close_h16 - close_h12

    # Condicion de cuantil inferior sobre la propia barra (solo valida en hora 20)
    quantile_level = df["low"] + q_lo * (df["high"] - df["low"])

    is_entry_bar = hour == 20
    raw_entry = (
        is_entry_bar
        & (df["close"] <= quantile_level)
        & (morning_diff >= 0)
    )

    pos = pd.Series(np.arange(len(df)), index=df.index)
    entry_pos = pos.where(raw_entry).ffill()
    bars_since_entry = pos - entry_pos

    entry_low = df["low"].where(raw_entry).ffill()
    entry_high = df["high"].where(raw_entry).ffill()
    target_level = entry_low + f_tgt * (entry_high - entry_low)

    trail_level = df["low"].shift(1).rolling(window=m_trail, min_periods=m_trail).min()

    hold_limit = hold_mult * m_trail

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["close_pos"] = close_pos
    out["morning_diff"] = morning_diff
    out["quantile_level"] = quantile_level
    out["raw_entry"] = raw_entry.astype(float)
    out["bars_since_entry"] = bars_since_entry
    out["target_level"] = target_level
    out["trail_level"] = trail_level
    out["hold_limit"] = hold_limit
    return out


def generate_signals(df, q_lo, f_tgt, m_trail, hold_mult):
    ind = indicators(df, q_lo, f_tgt, m_trail, hold_mult)
    hour = ind["hour"]

    entries = (ind["raw_entry"] > 0.5)

    target_hit = df["close"] >= ind["target_level"]
    trail_hit = df["close"] < ind["trail_level"]
    hold_hit = ind["bars_since_entry"] >= ind["hold_limit"]

    exit_raw = (target_hit | trail_hit | hold_hit).fillna(False)

    # La barra 00:00 del broker no es operable: si la salida se dispara ahi,
    # se difiere al cierre de la barra siguiente. Ambos terminos usan solo
    # el valor actual o el de la barra previa (causal).
    hour_prev = hour.shift(1)
    exit_raw_prev = exit_raw.shift(1).fillna(False)

    exits = (exit_raw & (hour != 0)) | (exit_raw_prev & (hour_prev == 0))

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits