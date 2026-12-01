import pandas as pd
import numpy as np

PARAM_SPACE = {
    "secuencia_n": (3, 10, "int"),
    "exp_tics": (1.2, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, secuencia_n, exp_tics, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Barra bajista: cierre inferior al cierre previo
    bearish = (close < close.shift(1)).astype(float)
    # Cuántas de las últimas secuencia_n barras fueron bajistas
    bearish_streak = bearish.rolling(secuencia_n).sum()

    # Volumen de tics medio de las 50 barras previas (excluye la barra actual)
    avg_vol_50 = volume.shift(1).rolling(50, min_periods=1).mean()
    vol_ratio = volume / avg_vol_50

    # Fuerza de recuperación: cierre respecto al punto medio de la barra
    midpoint = (high + low) / 2.0
    recovery_strength = close - midpoint
    # Cuerpo de la vela: positivo si cierra por encima de la apertura
    bullish_body = close - open_

    # Niveles de la secuencia bajista (máximo alto / mínimo bajo)
    seq_max_high = high.rolling(secuencia_n).max()
    seq_min_low = low.rolling(secuencia_n).min()

    out = pd.DataFrame(index=df.index)
    out["bearish_streak"] = bearish_streak
    out["vol_ratio"] = vol_ratio
    out["recovery_strength"] = recovery_strength
    out["bullish_body"] = bullish_body
    out["seq_max_high"] = seq_max_high
    out["seq_min_low"] = seq_min_low
    return out


def generate_signals(df, secuencia_n, exp_tics, hold_max):
    ind = indicators(df, secuencia_n, exp_tics, hold_max)
    close = df["close"]

    # Condición de cascada: secuencia_n cierres bajistas consecutivos con
    # expansión de tics en la última barra de la caída. Se calcula en la
    # barra final de la secuencia y se desplaza una barra para evaluarla
    # junto con la barra de recuperación siguiente (ya cerrada).
    streak_ok = ind["bearish_streak"] >= secuencia_n
    vol_ok = ind["vol_ratio"] > exp_tics
    seq_signal = (streak_ok & vol_ok).shift(1).fillna(False)

    # Barra de recuperación: vela alcista que cierra por encima de su
    # propio punto medio, ya cerrada en el momento de decidir la entrada.
    bullish_recovery = (ind["bullish_body"] > 0) & (ind["recovery_strength"] > 0)

    entries = (seq_signal & bullish_recovery).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    idx_array = np.arange(n)

    # Barras transcurridas desde la última entrada (propagación causal
    # hacia adelante del índice de la última entrada conocida).
    entry_idx_raw = np.where(entries.values, idx_array.astype(float), np.nan)
    entry_idx_ffill = pd.Series(entry_idx_raw, index=df.index).ffill()
    bars_since_entry = idx_array - entry_idx_ffill.values
    hold_exceeded = pd.Series(bars_since_entry >= hold_max, index=df.index).fillna(False)

    # Niveles de referencia de la secuencia bajista que originó la entrada,
    # fijados en el momento de entrar y propagados hacia adelante durante
    # la operación (sin usar información futura: se registran solo cuando
    # entries ya es conocida en esa barra).
    seq_max_at_entry = ind["seq_max_high"].shift(1)
    seq_min_at_entry = ind["seq_min_low"].shift(1)
    level_max_raw = np.where(entries.values, seq_max_at_entry.values, np.nan)
    level_min_raw = np.where(entries.values, seq_min_at_entry.values, np.nan)
    level_max = pd.Series(level_max_raw, index=df.index).ffill()
    level_min = pd.Series(level_min_raw, index=df.index).ffill()

    exit_up = (close > level_max).fillna(False)
    exit_down = (close < level_min).fillna(False)

    exits = (exit_up | exit_down | hold_exceeded).astype(bool)

    return entries, exits