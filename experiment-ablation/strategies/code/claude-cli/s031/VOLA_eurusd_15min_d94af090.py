import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_bars": (1, 5, "int"),        # R: barras de 15min que definen el rango de apertura europea
    "lookback_bars": (2, 12, "int"),    # H: barras posteriores en las que se admite la ruptura
    "atr_period": (10, 35, "int"),      # periodo del ATR (en barras de 15min)
    "atr_min_mult": (0.1, 1.0, "float"),# amplitud minima del rango de apertura, en multiplos de ATR
    "atr_max_mult": (1.0, 3.5, "float"),# amplitud maxima del rango de apertura, en multiplos de ATR
}

OPEN_HOUR = 7        # 07:00 hora de Londres: inicio de la apertura europea
OPEN_MINUTE = 0
EXIT_HOUR = 15       # 15:30 hora de Londres: cierre forzado de la ventana de flujo europeo
EXIT_MINUTE = 30


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, range_bars, lookback_bars, atr_period, atr_min_mult, atr_max_mult):
    idx = df.index
    day = idx.normalize()
    minutes = idx.hour * 60 + idx.minute
    open_start_min = OPEN_HOUR * 60 + OPEN_MINUTE

    # posicion de cada barra dentro de su dia (0,1,2,...)
    bar_pos = pd.Series(np.arange(len(df)), index=idx).groupby(day).cumcount()

    # primera posicion del dia en la que ya empezo la sesion europea (>=07:00)
    is_open_bar = minutes >= open_start_min
    open_start_pos = (
        pd.Series(np.where(is_open_bar, bar_pos, np.nan), index=idx)
        .groupby(day)
        .transform("min")
    )

    # posicion relativa al inicio de la apertura europea (NaN antes de las 07:00)
    rel_pos = bar_pos - open_start_pos

    # las primeras `range_bars` barras desde la apertura definen el rango
    range_mask = (rel_pos >= 0) & (rel_pos < range_bars)

    high_masked = df["high"].where(range_mask)
    low_masked = df["low"].where(range_mask)

    range_high_running = high_masked.groupby(day).cummax().groupby(day).ffill()
    range_low_running = low_masked.groupby(day).cummin().groupby(day).ffill()

    # el rango queda definitivamente cerrado (conocido) al terminar la barra
    # numero `range_bars` desde la apertura; antes de eso es desconocido
    range_closed = rel_pos >= (range_bars - 1)
    range_high = range_high_running.where(range_closed).groupby(day).ffill()
    range_low = range_low_running.where(range_closed).groupby(day).ffill()
    range_width = range_high - range_low

    atr = _true_range(df).rolling(atr_period, min_periods=atr_period).mean()

    # barras transcurridas desde que el rango quedo cerrado (0 = barra de cierre)
    bars_since_range_close = (rel_pos - (range_bars - 1)).where(range_closed)

    out = pd.DataFrame(index=idx)
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["range_width"] = range_width
    out["atr"] = atr
    out["bars_since_range_close"] = bars_since_range_close
    out["session_minutes"] = minutes
    return out


def generate_signals(df, range_bars, lookback_bars, atr_period, atr_min_mult, atr_max_mult):
    ind = indicators(df, range_bars, lookback_bars, atr_period, atr_min_mult, atr_max_mult)
    idx = df.index
    day = idx.normalize()

    range_high = ind["range_high"]
    range_low = ind["range_low"]
    range_width = ind["range_width"]
    atr = ind["atr"]
    bars_since_close = ind["bars_since_range_close"]
    minutes = ind["session_minutes"]

    # el rango debe reflejar flujo real (no demasiado estrecho) pero sin
    # perseguir un movimiento ya completado (no demasiado ancho)
    valid_width = (
        range_width.notna()
        & atr.notna()
        & (range_width > atr_min_mult * atr)
        & (range_width < atr_max_mult * atr)
    )

    # solo se admite ruptura dentro de las H barras posteriores al cierre del rango
    in_entry_window = (
        bars_since_close.notna()
        & (bars_since_close >= 1)
        & (bars_since_close <= lookback_bars)
    )

    breakout = df["close"] > range_high

    raw_entry = in_entry_window & breakout & valid_width & range_high.notna()

    # una sola entrada por dia: se queda solo la primera señal valida
    entry_cum = raw_entry.groupby(day).cumsum()
    entries = raw_entry & (entry_cum == 1)

    # salida por hora fija (fin de la ventana de flujo europeo) ...
    exit_time_hit = minutes >= (EXIT_HOUR * 60 + EXIT_MINUTE)
    # ... o antes, si el precio cierra por debajo del minimo del rango (ruptura fallida)
    stop_hit = range_low.notna() & (df["close"] < range_low)

    exits = exit_time_hit | stop_hit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits