import pandas as pd


PARAM_SPACE = {
    "squeeze_n": (5, 30, "int"),
    "squeeze_mult": (0.5, 3.0, "float"),
    "tick_mult": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "trail_mult": (0.5, 4.0, "float"),
}

# Límite temporal de la operación. No es un parámetro libre de optimización:
# no forma parte de PARAM_SPACE ni se declara en las firmas, es una constante
# de diseño de la salida por tiempo.
_HOLD_MAX_BARS = 60


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n).mean()


def indicators(df, squeeze_n, squeeze_mult, tick_mult, atr_n, trail_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    atr = _atr(df, atr_n)

    # Rango de compresión: máximo - mínimo de las últimas squeeze_n barras
    # cerradas, evaluado en cada barra (solo usa datos hasta esa barra).
    recent_range = high.rolling(squeeze_n).max() - low.rolling(squeeze_n).min()

    # ATR de referencia "squeeze_n barras atrás": puramente pasado, sin fuga.
    atr_squeeze_ago = atr.shift(squeeze_n)

    compression = (recent_range < squeeze_mult * atr_squeeze_ago).astype(float)

    # Nivel de ruptura: máximo de las squeeze_n barras ANTERIORES a la actual
    # (no incluye la barra en curso), para no comparar el cierre contra un
    # máximo que él mismo integra.
    breakout_level = high.rolling(squeeze_n).max().shift(1)

    # Media de volumen de tics de las atr_n barras previas (excluye la barra
    # actual) para confirmar expansión de actividad.
    vol_avg = volume.rolling(atr_n).mean().shift(1)
    tick_ratio = volume / vol_avg

    out = pd.DataFrame(
        {
            "atr": atr,
            "recent_range": recent_range,
            "atr_squeeze_ago": atr_squeeze_ago,
            "compression": compression,
            "breakout_level": breakout_level,
            "vol_avg": vol_avg,
            "tick_ratio": tick_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, squeeze_n, squeeze_mult, tick_mult, atr_n, trail_mult):
    ind = indicators(df, squeeze_n, squeeze_mult, tick_mult, atr_n, trail_mult)
    close = df["close"]
    volume = df["volume"]

    # Compresión "en la barra previa": desplazamos el flag ya calculado sin
    # fuga (compression en t solo usa datos hasta t).
    compression_prev = ind["compression"].shift(1).fillna(0).astype(bool)

    breakout = (close > ind["breakout_level"]).fillna(False)
    tick_confirm = (volume > (tick_mult * ind["vol_avg"])).fillna(False)

    entries = compression_prev & breakout & tick_confirm
    entries = entries.fillna(False)

    # --- Gestión de salida (stop de seguimiento + tiempo máximo) ---
    groups = entries.cumsum()  # nueva "operación" en cada entrada
    atr = ind["atr"]

    running_max_close = close.groupby(groups).cummax()
    trailing_stop_level = running_max_close - trail_mult * atr
    bars_since_entry = groups.groupby(groups).cumcount()

    exit_trailing = close < trailing_stop_level
    exit_time = bars_since_entry >= _HOLD_MAX_BARS

    # Antes de la primera entrada (groups == 0) no hay posición que cerrar.
    exits = (exit_trailing | exit_time) & (groups > 0)
    exits = exits.fillna(False)

    return entries, exits