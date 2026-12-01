import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.1, 1.5, "float"),
    "gap_max": (1.5, 5.0, "float"),
    "atr_period": (5, 30, "int"),
    "hold_bars": (1, 12, "int"),
    "range_pos_min": (0.3, 0.7, "float"),
}


def _daily_ohlc(df):
    """Agrega el marco intradía a barras diarias (open=primer valor,
    high=máximo, low=mínimo, close=último valor de cada fecha)."""
    day_key = pd.Series(df.index.date, index=df.index)
    grouped = df.groupby(day_key)
    daily = pd.DataFrame({
        "open": grouped["open"].first(),
        "high": grouped["high"].max(),
        "low": grouped["low"].min(),
        "close": grouped["close"].last(),
    })
    return daily, day_key


def indicators(df, gap_min, gap_max, atr_period, hold_bars, range_pos_min):
    daily, day_key = _daily_ohlc(df)

    # Cierre del día previo, conocido antes de que abra el día actual.
    prev_close = daily["close"].shift(1)

    # Gap de apertura de cada día contra el cierre previo.
    gap_day = daily["open"] / prev_close - 1.0

    # True range diario y ATR (en % del precio) calculados solo con
    # días completos anteriores: se hace shift(1) para que, al llegar
    # la primera barra del día D, solo se use información hasta D-1.
    tr_components = pd.concat([
        daily["high"] - daily["low"],
        (daily["high"] - prev_close).abs(),
        (daily["low"] - prev_close).abs(),
    ], axis=1)
    tr_day = tr_components.max(axis=1)
    atr_day = tr_day.rolling(atr_period, min_periods=atr_period).mean()
    atr_pct_day = atr_day / daily["close"]
    atr_pct_prev = atr_pct_day.shift(1)  # disponible al abrir el día D

    gap_norm_day = gap_day / atr_pct_prev.replace(0.0, np.nan)

    # Mapear valores diarios (indexados por fecha) de vuelta al índice
    # intradía; cada barra del día D recibe el valor calculado para D.
    gap = day_key.map(gap_day)
    atr_pct = day_key.map(atr_pct_prev)
    gap_norm = day_key.map(gap_norm_day)

    # Primera barra de cada fecha de negociación (sin declarar hora).
    is_first_bar = ~day_key.duplicated(keep="first")

    # Posición del cierre dentro del rango de su propia barra.
    bar_range = df["high"] - df["low"]
    range_position = (df["close"] - df["low"]) / bar_range.replace(0.0, np.nan)

    gap_ok = (gap_norm > gap_min) & (gap_norm < gap_max)
    momentum_ok = range_position > range_pos_min
    entry_condition = (is_first_bar & gap_ok & momentum_ok).fillna(False)

    out = pd.DataFrame({
        "gap": gap,
        "atr_pct": atr_pct,
        "gap_norm": gap_norm,
        "range_position": range_position,
        "is_first_bar": is_first_bar.astype(int),
        "entry_condition": entry_condition.astype(int),
    }, index=df.index)
    return out


def generate_signals(df, gap_min, gap_max, atr_period, hold_bars, range_pos_min):
    ind = indicators(df, gap_min, gap_max, atr_period, hold_bars, range_pos_min)
    entry_raw = ind["entry_condition"].astype(bool).to_numpy()

    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_low = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_raw[i]:
                in_position = True
                entries[i] = True
                entry_low = low[i]
                bars_held = 0
        else:
            bars_held += 1
            stop_hit = close[i] < entry_low
            time_hit = bars_held >= hold_bars
            if stop_hit or time_hit:
                exits[i] = True
                in_position = False
                entry_low = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits