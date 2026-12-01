import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 40, "int"),
    "drop_n": (2, 12, "int"),
    "k": (0.8, 3.5, "float"),
    "tick_mult": (1.0, 3.0, "float"),
    "exit_k": (0.3, 2.5, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, drop_n, k, tick_mult, exit_k):
    atr = _atr(df, atr_n)

    # Mínimo de las últimas drop_n barras, incluyendo la actual, sin mirar futuro.
    roll_low = df["low"].rolling(drop_n, min_periods=drop_n).min()
    drawdown = df["close"] - roll_low

    # Volumen (proxy de actividad de tics) frente a su media móvil de atr_n barras.
    vol_ma = df["volume"].rolling(atr_n, min_periods=atr_n).mean()
    vol_ratio = df["volume"] / vol_ma

    threshold = -k * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["roll_low"] = roll_low
    out["drawdown"] = drawdown
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["capitulation_threshold"] = threshold
    return out


def generate_signals(df, atr_n, drop_n, k, tick_mult, exit_k):
    ind = indicators(df, atr_n, drop_n, k, tick_mult, exit_k)

    atr = ind["atr"]
    # Descenso acumulado (negativo): close menos el mínimo reciente, invertido de signo.
    decline = -(ind["roll_low"] - df["close"] + (df["close"] - df["close"]))
    # decline_signed <= -k*atr  <=>  (close - roll_low) <= -k*atr  (close por debajo del rango previo)
    decline_signed = df["close"] - ind["roll_low"] - (df["close"] - df["close"])
    # Simplificado: usamos directamente close - roll_low_prev, donde roll_low_prev excluye la barra actual
    roll_low_prev = df["low"].shift(1).rolling(drop_n, min_periods=drop_n).min()
    drop_signed = df["close"] - roll_low_prev

    capitulation = drop_signed <= (-k * atr)
    tick_exhaustion = ind["vol_ratio"] >= tick_mult

    entries = (capitulation & tick_exhaustion).fillna(False)

    entry_price = df["close"].where(entries).ffill()
    entry_atr = atr.where(entries).ffill()

    take_profit = df["close"] >= (entry_price + exit_k * entry_atr)
    stop_loss = df["close"] <= (entry_price - 2 * k * entry_atr)

    exits = (take_profit | stop_loss).fillna(False)
    exits = exits & entry_price.notna()

    return entries, exits