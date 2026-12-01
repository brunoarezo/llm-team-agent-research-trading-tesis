import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (7, 28, "int"),
    "d_min": (0.5, 3.0, "float"),
    "k_rng": (0.3, 1.5, "float"),
    "tp_atr": (0.5, 3.0, "float"),
    "sl_atr": (0.5, 3.0, "float"),
}


def _session_date(df):
    # Fecha calendario de cada barra (informacion de calendario, no de precio;
    # totalmente conocida en el instante de la barra, no introduce fuga).
    return pd.Series(df.index.date, index=df.index)


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def _core(df, atr_period, d_min, k_rng, tp_atr, sl_atr):
    date = _session_date(df)

    # --- ATR ---
    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # --- referencia intradia p0: cierre de la primera barra de la jornada ---
    is_first_bar = date.ne(date.shift(1))
    is_first_bar.iloc[0] = True
    p0_raw = df["close"].where(is_first_bar)
    p0 = p0_raw.groupby(date).ffill()  # causal: solo usa barras pasadas dentro del dia

    disp = (df["close"] - p0) / atr

    # --- agotamiento del rango (barra t mas estrecha que la anterior) ---
    rng = df["high"] - df["low"]
    rng_prev = rng.shift(1)

    # --- posicion de la barra dentro de la jornada (causal, solo cuenta pasado) ---
    bar_num = date.groupby(date).cumcount()

    # --- longitud esperada de la jornada, estimada con la jornada ANTERIOR
    # completa (informacion ya materializada: nunca usa barras futuras del dia
    # en curso, solo el conteo final de un dia ya cerrado) ---
    daily_size = df.groupby(date).size()
    daily_size_prev = daily_size.shift(1)
    expected_bars = date.map(daily_size_prev)

    is_last_bar = (bar_num >= (expected_bars - 1)).fillna(False)
    is_not_last_bar = ~is_last_bar

    # --- condicion de entrada (evaluada al cierre de la barra t) ---
    raw_entry = (
        (disp < -d_min)
        & is_not_last_bar
        & (rng < k_rng * rng_prev)
        & disp.notna()
        & rng_prev.notna()
    )
    # se ejecuta en la apertura de la barra siguiente
    entries = raw_entry.shift(1, fill_value=False)

    # --- precio de entrada activo, propagado (solo hacia adelante y dentro
    # de la misma jornada, se reinicia cada dia) ---
    entry_price_raw = df["open"].where(entries)
    entry_price = entry_price_raw.groupby(date).ffill()

    tp_level = entry_price + tp_atr * atr
    sl_level = entry_price - sl_atr * atr

    tp_hit = df["close"] >= tp_level
    sl_hit = df["close"] <= sl_level

    exits = (tp_hit | sl_hit | is_last_bar).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["p0"] = p0
    out["disp"] = disp
    out["rng"] = rng
    out["rng_prev"] = rng_prev
    out["bar_num"] = bar_num.astype(float)
    out["expected_bars"] = expected_bars
    out["is_not_last_bar"] = is_not_last_bar
    out["entry_price"] = entry_price
    out["tp_level"] = tp_level
    out["sl_level"] = sl_level

    entries = pd.Series(entries.to_numpy(copy=True), index=df.index, dtype=bool)
    exits = pd.Series(exits.to_numpy(copy=True), index=df.index, dtype=bool)

    return out, entries, exits


def indicators(df, atr_period, d_min, k_rng, tp_atr, sl_atr):
    out, _, _ = _core(df, atr_period, d_min, k_rng, tp_atr, sl_atr)
    return out


def generate_signals(df, atr_period, d_min, k_rng, tp_atr, sl_atr):
    _, entries, exits = _core(df, atr_period, d_min, k_rng, tp_atr, sl_atr)
    return entries, exits