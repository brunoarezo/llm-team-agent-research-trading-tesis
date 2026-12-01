import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_mult": (1.2, 4.0, "float"),
    "ret_thr": (0.3, 2.5, "float"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "atr_period": (5, 30, "int"),
}


def _daily_building_blocks(df, atr_period):
    """Construye, de forma causal, los bloques diarios: barra de cierre del
    día, su posicion dentro del dia, ATR(atr_period) y niveles derivados."""
    date = pd.Series(df.index.normalize(), index=df.index)

    grp = df.groupby(date)
    day_size = grp["close"].transform("size")
    day_cumcount = grp.cumcount()

    is_close_bar = day_cumcount == (day_size - 1)
    is_second_bar = day_cumcount == 1

    # True Range / ATR, solo con datos pasados (shift(1) hacia atras)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    return date, is_close_bar, is_second_bar, atr


def indicators(df, vol_mult, ret_thr, hold_bars, stop_atr, atr_period):
    date, is_close_bar, is_second_bar, atr = _daily_building_blocks(df, atr_period)
    atr_safe = atr.replace(0.0, np.nan)

    day_range = (df["high"] - df["low"]).replace(0.0, np.nan)
    close_quartile_level = df["low"] + 0.25 * day_range
    quartile_gap = (close_quartile_level - df["close"]) / day_range  # >0 => en cuartil inferior

    bar_return = df["close"] - df["close"].shift(1)
    ret_in_atr = bar_return / atr_safe  # retorno normalizado por ATR

    # Volumen de las barras de cierre, media de las 20 previas (sin incluir la actual)
    vol_close = df["volume"].where(is_close_bar)
    vol_close_compact = vol_close.dropna()
    vol_close_mean_compact = vol_close_compact.rolling(window=20, min_periods=5).mean().shift(1)
    vol_close_mean = vol_close_mean_compact.reindex(df.index, method="ffill")
    vol_ratio = df["volume"] / vol_close_mean.replace(0.0, np.nan)

    # Condicion combinada evaluada EN la barra de cierre del dia
    close_bar_signal = (
        (df["close"] < close_quartile_level)
        & (vol_ratio > vol_mult)
        & (ret_in_atr < -ret_thr)
        & is_close_bar
    )

    # Mapear la senal/niveles de la barra de cierre del dia D al dia D+1 (shift(1) causal sobre serie diaria)
    mid_level_close_bar = ((df["high"] + df["low"]) / 2.0).where(is_close_bar)
    low_close_bar = df["low"].where(is_close_bar)
    atr_close_bar = atr.where(is_close_bar)

    daily_signal = close_bar_signal.groupby(date).max()
    daily_mid = mid_level_close_bar.groupby(date).max()
    daily_low = low_close_bar.groupby(date).max()
    daily_atr = atr_close_bar.groupby(date).max()

    prev_day_signal = daily_signal.shift(1)
    prev_day_mid = daily_mid.shift(1)
    prev_day_low = daily_low.shift(1)
    prev_day_atr = daily_atr.shift(1)

    signal_for_bar = date.map(prev_day_signal).fillna(False).astype(bool)
    mid_level_for_bar = date.map(prev_day_mid)
    stop_level_for_bar = date.map(prev_day_low) - stop_atr * date.map(prev_day_atr)

    out = pd.DataFrame(index=df.index)
    out["quartile_gap"] = quartile_gap
    out["vol_ratio"] = vol_ratio
    out["ret_in_atr"] = ret_in_atr
    out["atr"] = atr
    out["is_close_bar"] = is_close_bar.astype(int)
    out["is_second_bar"] = is_second_bar.astype(int)
    out["close_bar_signal_prev_day"] = signal_for_bar.astype(int)
    out["mid_level"] = mid_level_for_bar.ffill()
    out["stop_level"] = stop_level_for_bar.ffill()
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, vol_mult, ret_thr, hold_bars, stop_atr, atr_period):
    ind = indicators(df, vol_mult, ret_thr, hold_bars, stop_atr, atr_period)

    is_second_bar = ind["is_second_bar"].astype(bool)
    signal_prev_day = ind["close_bar_signal_prev_day"].astype(bool)

    entries = (signal_prev_day & is_second_bar).fillna(False)

    mid_level = ind["mid_level"]
    stop_level = ind["stop_level"]

    # Barras transcurridas desde la ultima entrada (causal: solo usa el pasado)
    entry_flag = entries.astype(int)
    group_id = entry_flag.cumsum()
    bars_since_entry = df.groupby(group_id).cumcount()
    has_had_entry = group_id > 0

    hold_exit = has_had_entry & (bars_since_entry >= hold_bars)
    mid_exit = has_had_entry & mid_level.notna() & (df["close"] >= mid_level)
    stop_exit = has_had_entry & stop_level.notna() & (df["low"] <= stop_level)

    exits = (hold_exit | mid_exit | stop_exit).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits