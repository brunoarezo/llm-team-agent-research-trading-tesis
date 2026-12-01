import numpy as np
import pandas as pd

PARAM_SPACE = {
    "barras_apertura": (1, 6, "int"),
    "umbral_gap": (0.1, 2.0, "float"),
    "mult_actividad": (0.5, 3.0, "float"),
    "barras_hold": (2, 24, "int"),
}


def _build_base(df):
    """Construye las series intermedias comunes (sin lookahead)."""
    idx = df.index
    day = idx.normalize()
    day_series = pd.Series(day, index=idx)

    grouped_by_day = df.groupby(day)

    bar_idx = grouped_by_day.cumcount()
    max_bar_idx = bar_idx.groupby(day).transform("max")

    day_open = grouped_by_day["open"].transform("first")

    # Agregados diarios (un valor por día de calendario)
    daily_open = grouped_by_day["open"].first()
    daily_high = grouped_by_day["high"].max()
    daily_low = grouped_by_day["low"].min()
    daily_close = grouped_by_day["close"].last()

    prev_close_daily = daily_close.shift(1)

    tr1 = daily_high - daily_low
    tr2 = (daily_high - prev_close_daily).abs()
    tr3 = (daily_low - prev_close_daily).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr14_daily = tr.rolling(14, min_periods=14).mean()
    # ATR "visible" para el día t: solo usa barras diarias cerradas de días
    # ANTERIORES a t (shift adicional de 1 día).
    atr14_for_today = atr14_daily.shift(1)

    gap_daily = daily_open / prev_close_daily - 1.0
    atr_pct_daily = atr14_for_today / prev_close_daily

    gap = day_series.map(gap_daily)
    atr_pct = day_series.map(atr_pct_daily)
    prev_close_bar = day_series.map(prev_close_daily)

    # Mínimo acumulado del día (solo barras ya cerradas, incluida la actual)
    cum_min_low = grouped_by_day["low"].cummin()

    # Volumen medio acumulado del día (solo barras ya cerradas)
    cum_vol_sum = grouped_by_day["volume"].cumsum()
    cum_mean_vol = cum_vol_sum / (bar_idx + 1)

    # Volumen medio histórico para la misma posición horaria, usando solo
    # los últimos 20 días ANTERIORES (sin el día actual).
    tmp = pd.DataFrame(
        {"day": day.values, "bidx": bar_idx.values, "volume": df["volume"].values},
        index=idx,
    )
    vol_pivot = tmp.pivot_table(index="day", columns="bidx", values="volume", aggfunc="mean")
    vol_pivot = vol_pivot.sort_index()
    avg_pivot = vol_pivot.shift(1).rolling(20, min_periods=20).mean()
    avg_stack = avg_pivot.stack()

    keys = pd.Series(list(zip(day.values, bar_idx.values)), index=idx)
    avg_vol_slot = keys.map(avg_stack)

    cum_avg_slot_sum = avg_vol_slot.groupby(day).cumsum()
    cum_avg_slot_mean = cum_avg_slot_sum / (bar_idx + 1)

    vol_ratio = cum_mean_vol / cum_avg_slot_mean

    # Posición del cierre dentro del rango de la barra actual
    rng = df["high"] - df["low"]
    close_position = (df["close"] - df["low"]) / rng.replace(0.0, np.nan)
    close_position = close_position.fillna(0.0)

    return {
        "bar_idx": bar_idx,
        "max_bar_idx": max_bar_idx,
        "day_open": day_open,
        "gap": gap,
        "atr_pct": atr_pct,
        "prev_close_bar": prev_close_bar,
        "cum_min_low": cum_min_low,
        "cum_mean_vol": cum_mean_vol,
        "cum_avg_slot_mean": cum_avg_slot_mean,
        "vol_ratio": vol_ratio,
        "close_position": close_position,
    }


def indicators(df, barras_apertura, umbral_gap, mult_actividad, barras_hold):
    b = _build_base(df)

    out = pd.DataFrame(index=df.index)
    out["bar_idx"] = b["bar_idx"]
    out["max_bar_idx"] = b["max_bar_idx"]
    out["day_open"] = b["day_open"]
    out["gap"] = b["gap"]
    out["atr_pct"] = b["atr_pct"]
    out["gap_threshold"] = -umbral_gap * b["atr_pct"]
    out["prev_close_bar"] = b["prev_close_bar"]
    out["cum_min_low"] = b["cum_min_low"]
    out["close_position"] = b["close_position"]
    out["vol_ratio"] = b["vol_ratio"]
    out["mult_actividad_umbral"] = mult_actividad
    out["barras_apertura"] = barras_apertura
    out["barras_hold"] = barras_hold
    return out


def generate_signals(df, barras_apertura, umbral_gap, mult_actividad, barras_hold):
    b = _build_base(df)

    bar_idx = b["bar_idx"]
    is_entry_bar = bar_idx == (barras_apertura - 1)

    gap_cond = b["gap"] < (-umbral_gap * b["atr_pct"])
    extend_cond = b["cum_min_low"] < b["day_open"]
    absorb_cond = b["close_position"] >= (2.0 / 3.0)
    activity_cond = b["vol_ratio"] > mult_actividad

    entries = is_entry_bar & gap_cond & extend_cond & absorb_cond & activity_cond
    entries = entries.fillna(False).astype(bool)

    recover_cond = df["close"] >= b["prev_close_bar"]
    hold_cond = bar_idx >= (barras_apertura - 1 + barras_hold)
    session_end_cond = bar_idx == b["max_bar_idx"]

    exits = recover_cond | hold_cond | session_end_cond
    exits = exits.fillna(False).astype(bool)

    return entries, exits