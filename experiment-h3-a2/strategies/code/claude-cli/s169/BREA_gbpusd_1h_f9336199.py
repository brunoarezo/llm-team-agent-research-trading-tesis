import pandas as pd
import numpy as np

# --- Anclas de calendario, fijas por diseño (no son parámetros de ajuste: ---
# --- delimitan sesiones reales, no se "optimizan" sobre el histórico)     ---
H_ASIAN_INI = 0   # 00:00 UTC: apertura de Tokio
H_ASIAN_FIN = 7   # 07:00 UTC: el rango asiático queda cerrado por completo
H_OP_INI = 7      # 07:00 UTC: apertura de Londres, comienza la ventana de ejecución
H_OP_FIN = 16      # 16:00 UTC: fin de la ventana de ejecución (cierre forzoso)

PARAM_SPACE = {
    "k_buffer": (0.0, 0.30, "float"),
    "rango_max_atr": (0.3, 3.0, "float"),
    "hold_bars": (1, 12, "int"),
    "atr_period": (5, 30, "int"),
}


def indicators(df, k_buffer, rango_max_atr, hold_bars, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hour = pd.Series(df.index.hour, index=df.index)
    day = pd.Series(df.index.floor("D"), index=df.index)

    is_asian = (hour >= H_ASIAN_INI) & (hour < H_ASIAN_FIN)

    # --- ATR(atr_period) causal: solo usa la barra actual y anteriores ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # --- Rango asiático construido de forma estrictamente causal ---
    # Dentro de la ventana asiática, se acumula el máximo/mínimo visto HASTA
    # esa barra (cummax/cummin, nunca el máximo/mínimo de toda la ventana).
    # Fuera de la ventana asiática el valor queda en NaN y luego se
    # propaga hacia adelante (ffill) el último valor ya conocido: eso
    # significa que el rango asiático completo solo queda "congelado" y
    # disponible a partir de la última barra de la ventana asiática, nunca
    # antes. ffill solo mira hacia el pasado, no hacia el futuro.
    asian_high_masked = high.where(is_asian)
    asian_low_masked = low.where(is_asian)

    asian_high_cummax = asian_high_masked.groupby(day).cummax()
    asian_low_cummin = asian_low_masked.groupby(day).cummin()

    asian_high = asian_high_cummax.groupby(day).ffill()
    asian_low = asian_low_cummin.groupby(day).ffill()

    asian_amplitude = asian_high - asian_low
    amplitude_in_atr = asian_amplitude / atr.replace(0.0, np.nan)
    breakout_level = asian_high + k_buffer * asian_amplitude

    out = pd.DataFrame(
        {
            "atr": atr,
            "asian_high": asian_high,
            "asian_low": asian_low,
            "asian_amplitude": asian_amplitude,
            "amplitude_in_atr": amplitude_in_atr,
            "breakout_level": breakout_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_buffer, rango_max_atr, hold_bars, atr_period):
    ind = indicators(df, k_buffer, rango_max_atr, hold_bars, atr_period)

    close = df["close"]
    hour = pd.Series(df.index.hour, index=df.index)
    day = pd.Series(df.index.floor("D"), index=df.index)

    # Ventana de ejecución para ENTRADAS: se deja fuera la última hora
    # (H_OP_FIN) para que esa barra quede reservada exclusivamente al
    # cierre forzoso de fin de ventana, sin solaparse con una entrada.
    is_op_entry = (hour >= H_OP_INI) & (hour < H_OP_FIN)

    valid_asian = ind["asian_amplitude"].notna()
    narrow_enough = ind["amplitude_in_atr"] < rango_max_atr
    breakout_up = close > ind["breakout_level"]

    raw_entry = is_op_entry & valid_asian & narrow_enough & breakout_up

    # Una sola entrada por día: solo se conserva la primera ruptura válida.
    entry_rank = raw_entry.groupby(day).cumsum()
    entries = raw_entry & (entry_rank == 1)

    # Estado "en posición" dentro del día, construido de forma causal a
    # partir de la propia señal de entrada (nunca mirando hacia adelante).
    has_entered = entries.groupby(day).cumsum() >= 1
    bars_since_entry = has_entered.groupby(day).cumsum() - 1

    exit_invalidation = close < ind["asian_high"]
    exit_hold = bars_since_entry >= hold_bars
    exit_window_end = hour >= H_OP_FIN

    exits = has_entered & (exit_invalidation | exit_hold | exit_window_end)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits