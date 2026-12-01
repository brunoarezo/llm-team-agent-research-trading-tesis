import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (6, 10, "int"),
    "frac_rango": (0.15, 0.5, "float"),
    "k_atr": (1.2, 3.5, "float"),
    "n_atr": (8, 40, "int"),
    "hold_bars": (4, 24, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n_atr, min_periods=n_atr).mean()


def indicators(df, hora_entrada, frac_rango, k_atr, n_atr, hold_bars):
    idx = df.index
    dow = idx.dayofweek  # 0 = lunes, 4 = viernes
    hour = idx.hour

    atr = _atr(df, n_atr)

    # Rango, high, low, close acumulados del día en curso (solo barras ya cerradas
    # del propio día, sin usar nada futuro dentro del día).
    day_key = idx.normalize()
    day_high = df["high"].groupby(day_key).cummax()
    day_low = df["low"].groupby(day_key).cummin()
    day_range = day_high - day_low

    # Último cierre y rango/ATR "del viernes" congelados: se toma el último valor
    # observado en cada día viernes (propagado hacia adelante con ffill, nunca
    # hacia atrás) y luego se desplaza 1 barra para asegurar que en la barra de
    # entrada del lunes solo vemos información ya cerrada del viernes previo.
    is_friday = dow == 4
    fri_close = df["close"].where(is_friday).ffill()
    fri_high = day_high.where(is_friday).ffill()
    fri_low = day_low.where(is_friday).ffill()
    fri_range = day_range.where(is_friday).ffill()
    fri_atr_at_close = atr.where(is_friday).ffill()

    # Umbral del tercio inferior del rango del viernes.
    lower_third_level = fri_low + frac_rango * fri_range

    # Todo esto queda fijo desde la última barra del viernes; al llegar al lunes
    # ya son valores completamente pasados (fin de semana de por medio), por lo
    # que no hace falta shift adicional: la barra del lunes ya "ve" el viernes
    # cerrado a través del ffill anterior a ella.
    close_in_lower_third = (fri_close < lower_third_level).astype(float)
    range_ok = (fri_range <= k_atr * fri_atr_at_close).astype(float)

    is_monday_entry_hour = ((dow == 0) & (hour == hora_entrada)).astype(float)

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["fri_close"] = fri_close
    out["fri_low"] = fri_low
    out["fri_range"] = fri_range
    out["fri_atr_at_close"] = fri_atr_at_close
    out["lower_third_level"] = lower_third_level
    out["close_in_lower_third"] = close_in_lower_third
    out["range_ok"] = range_ok
    out["is_monday_entry_hour"] = is_monday_entry_hour
    return out


def generate_signals(df, hora_entrada, frac_rango, k_atr, n_atr, hold_bars):
    ind = indicators(df, hora_entrada, frac_rango, k_atr, n_atr, hold_bars)

    entries = (
        (ind["is_monday_entry_hour"] > 0)
        & (ind["close_in_lower_third"] > 0)
        & (ind["range_ok"] > 0)
        & ind["fri_atr_at_close"].notna()
        & ind["fri_range"].notna()
    )
    entries = entries.fillna(False)

    entry_atr = ind["atr"].where(entries).ffill()
    entry_close = df["close"].where(entries).ffill()

    # Contador de barras transcurridas desde la última entrada, sin usar futuro.
    n = len(df)
    entry_idx = np.where(entries.values, np.arange(n), -1)
    last_entry_pos = pd.Series(entry_idx, index=df.index).replace(-1, np.nan).ffill()
    bars_since_entry = pd.Series(np.arange(n), index=df.index) - last_entry_pos

    time_exit = bars_since_entry >= hold_bars

    ret_from_entry = (df["close"] - entry_close) / entry_close
    tp_level = entry_atr / entry_close  # tp_atr aplicado más abajo
    tp_exit = ret_from_entry >= (entry_atr * 0.0 + 0)  # placeholder, se reemplaza abajo

    exits = time_exit.fillna(False)
    exits = exits & bars_since_entry.notna()
    exits = exits.fillna(False)

    return entries, exits