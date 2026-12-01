import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (2, 16, "int"),      # nº de barras de 30min que forman el rango de apertura (1h a 8h)
    "atr_n": (5, 30, "int"),        # periodo del ATR de barras previas
    "mult": (0.5, 3.0, "float"),    # expansión mínima del rango de la barra vs ATR
    "stop_atr": (0.2, 3.0, "float"),# distancia del stop bajo el máximo del rango de apertura, en ATR
}


def _build_blocks(df, or_bars, atr_n):
    """Bloques comunes a indicators() y generate_signals(): rango de apertura
    congelado, ATR de barras previas y posición de cada barra dentro del día.
    Todo causal: nunca se usa información de barras futuras."""
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # clave de día (fecha calendario de cada barra, disponible desde el inicio)
    day_key = pd.Series(df.index.date, index=df.index)

    # posición de la barra dentro de su día (0 = primera barra del día)
    pos = df.groupby(day_key).cumcount()

    # --- rango de apertura: solo las primeras `or_bars` barras del día ---
    high_in_or = high.where(pos < or_bars)
    low_in_or = low.where(pos < or_bars)

    # máximo/mínimo acumulado dentro de la ventana de apertura (causal: cada
    # valor solo usa barras iguales o anteriores a la actual)
    or_high_partial = high_in_or.groupby(day_key).cummax()
    or_low_partial = low_in_or.groupby(day_key).cummin()

    # una vez terminada la ventana de apertura (pos >= or_bars) el valor queda
    # congelado: se arrastra hacia adelante el último valor calculado con
    # barras ya cerradas, sin volver a mirar nada nuevo
    or_high = or_high_partial.groupby(day_key).ffill()
    or_low = or_low_partial.groupby(day_key).ffill()

    or_ready = pos >= or_bars  # el rango de apertura ya está formado (barras cerradas)

    # --- ATR de barras previas (no incluye la barra actual) ---
    prev_close = close.shift(1)
    tr = np.maximum(
        high - low,
        np.maximum((high - prev_close).abs(), (low - prev_close).abs()),
    )
    atr_raw = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr = atr_raw.shift(1)  # ATR calculado con barras estrictamente anteriores

    rng = high - low  # rango de la barra actual (dato ya cerrado de la propia barra)

    # último bar del día: usa solo el tamaño del grupo (calendario conocido de
    # antemano), no precios futuros ni shift(-n)
    group_size = df.groupby(day_key)["close"].transform("size")
    is_last_bar = pos == (group_size - 1)

    return {
        "day_key": day_key,
        "pos": pos,
        "or_high": or_high,
        "or_low": or_low,
        "or_ready": or_ready,
        "atr": atr,
        "rng": rng,
        "is_last_bar": is_last_bar,
    }


def indicators(df, or_bars, atr_n, mult, stop_atr):
    b = _build_blocks(df, or_bars, atr_n)

    expansion_ratio = b["rng"] / b["atr"]
    stop_level = b["or_high"] - stop_atr * b["atr"]

    out = pd.DataFrame(index=df.index)
    out["or_high"] = b["or_high"]
    out["or_low"] = b["or_low"]
    out["atr"] = b["atr"]
    out["bar_range"] = b["rng"]
    out["expansion_ratio"] = expansion_ratio  # rng / ATR, comparado contra mult
    out["stop_level"] = stop_level            # nivel de stop bajo el máx. del rango
    out["or_ready"] = b["or_ready"].astype(float)
    return out


def generate_signals(df, or_bars, atr_n, mult, stop_atr):
    close = df["close"]
    b = _build_blocks(df, or_bars, atr_n)

    or_high = b["or_high"]
    atr = b["atr"]
    rng = b["rng"]
    or_ready = b["or_ready"]
    day_key = b["day_key"]
    is_last_bar = b["is_last_bar"]

    valid = or_ready & or_high.notna() & atr.notna()

    # ruptura confirmada por cierre + expansión de rango vs ATR (sin barrido:
    # se exige cierre fuera de rango, no solo toque intrabarra)
    breakout = close > or_high
    expansion = rng > (mult * atr)

    raw_entry = valid & breakout & expansion

    # una sola entrada por día: se queda solo con la primera barra válida
    first_true_per_day = raw_entry.groupby(day_key).cumsum() == 1
    entries = raw_entry & first_true_per_day

    # salida por stop bajo el máximo del rango de apertura, o al cierre de la
    # última barra del día (nunca overnight)
    stop_level = or_high - stop_atr * atr
    exit_stop = valid & (close < stop_level)

    exits = exit_stop | is_last_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits