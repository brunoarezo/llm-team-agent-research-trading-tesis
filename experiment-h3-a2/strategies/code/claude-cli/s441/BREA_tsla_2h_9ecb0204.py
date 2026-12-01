import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_mult": (0.1, 1.5, "float"),
    "stop_mult": (0.25, 2.5, "float"),
    "target_mult": (1.0, 4.0, "float"),
}


def _daily_building_blocks(df):
    """Bloques comunes: día calendario, primer bar de cada día, ATR(14),
    y agregados del día ANTERIOR (máximo y cierre) sin fuga de información."""
    day = pd.Series(df.index.normalize(), index=df.index)
    day_shifted = day.shift(1)
    is_first_bar = (day != day_shifted)
    is_first_bar.iloc[0] = True

    # True Range / ATR(14) usando solo el cierre previo (shift(1)), sin mirar adelante.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    # Agregados por día calendario, desplazados un día: representan SOLO el día
    # hábil anterior completo, nunca el día en curso.
    daily = df.groupby(day).agg(day_high=("high", "max"), day_close=("close", "last"))
    daily_prev = daily.shift(1)
    prev_day_high = day.map(daily_prev["day_high"])
    prev_day_close = day.map(daily_prev["day_close"])

    return day, is_first_bar, atr14, prev_day_high, prev_day_close


def indicators(df, gap_mult, stop_mult, target_mult):
    day, is_first_bar, atr14, prev_day_high, prev_day_close = _daily_building_blocks(df)

    gap_size = df["open"] - prev_day_close
    gap_in_atr = gap_size / atr14

    # Mediana de volumen de las primeras barras de sesión de los últimos 20 días
    # hábiles, EXCLUYENDO la barra actual (shift(1) sobre la serie reducida a
    # primeras barras).
    first_bar_volume = df["volume"].where(is_first_bar).dropna()
    fb_vol_median_20 = first_bar_volume.rolling(20, min_periods=5).median().shift(1)
    volume_median_20 = fb_vol_median_20.reindex(df.index)

    cond1 = gap_in_atr >= gap_mult
    cond2 = df["close"] > prev_day_high
    cond3 = df["volume"] > volume_median_20

    valid = atr14.notna() & prev_day_high.notna() & prev_day_close.notna() & volume_median_20.notna()
    entry_signal = (is_first_bar & cond1 & cond2 & cond3 & valid).fillna(False)

    # Niveles de la tesis, fijados en la barra de confirmación y propagados
    # hacia adelante (ffill solo usa información pasada) hasta la siguiente señal.
    confirm_low = df["low"].where(entry_signal).ffill()
    confirm_atr = atr14.where(entry_signal).ffill()
    confirm_prevday_high = prev_day_high.where(entry_signal).ffill()
    entry_close_price = df["close"].where(entry_signal).ffill()

    stop_level = confirm_low - stop_mult * confirm_atr
    target_level = entry_close_price + target_mult * confirm_atr

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["prev_day_high"] = prev_day_high
    out["prev_day_close"] = prev_day_close
    out["gap_in_atr"] = gap_in_atr
    out["volume_median_20"] = volume_median_20
    out["is_first_bar"] = is_first_bar
    out["entry_signal_raw"] = entry_signal
    out["confirm_low"] = confirm_low
    out["confirm_atr"] = confirm_atr
    out["confirm_prevday_high"] = confirm_prevday_high
    out["entry_close_price"] = entry_close_price
    out["stop_level"] = stop_level
    out["target_level"] = target_level
    return out


def generate_signals(df, gap_mult, stop_mult, target_mult):
    ind = indicators(df, gap_mult, stop_mult, target_mult)

    entries = ind["entry_signal_raw"].fillna(False).astype(bool)

    close = df["close"]
    exit_stop = close < ind["stop_level"]
    exit_target = close >= ind["target_level"]
    exit_thesis = close < ind["confirm_prevday_high"]

    exits = (exit_stop | exit_target | exit_thesis).fillna(False).astype(bool)

    return entries, exits