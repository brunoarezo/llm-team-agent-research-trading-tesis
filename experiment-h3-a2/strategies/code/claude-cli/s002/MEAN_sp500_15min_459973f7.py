import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_threshold": (0.2, 1.2, "float"),
    "atr_bars": (10, 40, "int"),
    "stop_mult": (0.5, 2.0, "float"),
    "close_position_min": (0.0, 0.8, "float"),
    "max_hold_bars": (13, 52, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, gap_threshold, atr_bars, stop_mult, close_position_min, max_hold_bars):
    atr_bars = int(atr_bars)
    max_hold_bars = int(max_hold_bars)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    # --- ATR aproximado con barras de 15min, conocido antes de que abra la barra actual ---
    tr = _true_range(df)
    atr = tr.rolling(window=atr_bars, min_periods=atr_bars).mean()
    atr_prior = atr.shift(1)  # valor de ATR calculado SIN usar la barra actual

    # --- detección causal del primer bar de cada sesión (solo usa el bar anterior) ---
    date_labels = pd.Series(df.index, index=df.index).dt.normalize()
    is_session_start = date_labels != date_labels.shift(1)
    if len(is_session_start) > 0:
        is_session_start.iloc[0] = True

    # cierre de la sesión anterior: el bar inmediatamente previo al primer bar del día
    prev_session_close = close.shift(1)

    gap_ratio = (open_ - prev_session_close) / atr_prior.replace(0, np.nan)

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    raw_entry = (
        is_session_start
        & (gap_ratio < -gap_threshold)
        & (close_position > close_position_min)
    ).fillna(False)

    # id de posición: se incrementa en cada entrada, permite propagar hacia adelante
    # (solo con información pasada/presente) el precio y niveles de la operación activa
    entry_id = raw_entry.astype(int).cumsum()

    entry_price = close.where(raw_entry)
    entry_price = entry_price.groupby(entry_id).ffill()

    target_price = prev_session_close.where(raw_entry)
    target_price = target_price.groupby(entry_id).ffill()

    atr_at_entry = atr_prior.where(raw_entry)
    atr_at_entry = atr_at_entry.groupby(entry_id).ffill()

    stop_price = entry_price - stop_mult * atr_at_entry

    position_active = entry_id > 0
    bars_since_entry = entry_id.groupby(entry_id).cumcount().astype(float)
    bars_since_entry = pd.Series(bars_since_entry.values, index=df.index)
    bars_since_entry = bars_since_entry.where(position_active)

    hit_target = position_active & (high >= target_price)
    hit_stop = position_active & (low <= stop_price)
    hit_time = position_active & (bars_since_entry >= max_hold_bars)

    out = pd.DataFrame(
        {
            "gap_ratio": gap_ratio,
            "atr": atr,
            "atr_prior": atr_prior,
            "close_position": close_position,
            "is_session_start": is_session_start.astype(float),
            "entry_signal": raw_entry.astype(float),
            "entry_price": entry_price,
            "target_price": target_price,
            "stop_price": stop_price,
            "bars_since_entry": bars_since_entry,
            "hit_target": hit_target.astype(float),
            "hit_stop": hit_stop.astype(float),
            "hit_time": hit_time.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_threshold, atr_bars, stop_mult, close_position_min, max_hold_bars):
    ind = indicators(df, gap_threshold, atr_bars, stop_mult, close_position_min, max_hold_bars)

    entries = ind["entry_signal"] > 0.5
    exits = (ind["hit_target"] > 0.5) | (ind["hit_stop"] > 0.5) | (ind["hit_time"] > 0.5)

    # no cerrar en el mismo bar en el que se abre la posición
    exits = exits & ~entries

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits