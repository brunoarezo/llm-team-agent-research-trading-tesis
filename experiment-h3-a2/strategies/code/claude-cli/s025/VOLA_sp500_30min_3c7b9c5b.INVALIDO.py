import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "atr_mult": (1.0, 4.0, "float"),
    "ma_len": (10, 100, "int"),
    "hold_bars": (1, 20, "int"),
}


def _session_clock(df):
    """Detecta, a partir de los propios timestamps del feed (sin tocar
    precios), la hora de la última barra y de la primera barra de cada
    sesión diaria. Es metadato de calendario, no información futura de
    precio: en todo momento se sabe a qué hora cierra/abre el mercado."""
    idx = df.index
    day_key = idx.normalize()
    tod = idx.time
    tod_series = pd.Series(tod, index=day_key)
    last_per_day = tod_series.groupby(level=0).max()
    first_per_day = tod_series.groupby(level=0).min()
    close_time = last_per_day.mode().iloc[0]
    open_time = first_per_day.mode().iloc[0]
    return day_key, tod, close_time, open_time


def indicators(df, atr_len, atr_mult, ma_len, hold_bars):
    atr_len = max(int(round(atr_len)), 2)
    ma_len = max(int(round(ma_len)), 2)
    hold_bars = max(int(round(hold_bars)), 1)

    idx = df.index
    day_key, tod, close_time, open_time = _session_clock(df)

    close_flag = pd.Series((tod == close_time).astype(float), index=idx)
    open_flag = pd.Series((tod == open_time).astype(float), index=idx)

    # --- reconstrucción diaria a partir de las barras de 30min ---
    daily = df[["high", "low", "close"]].resample("D").agg(
        {"high": "max", "low": "min", "close": "last"}
    ).dropna(how="all")

    prev_close = daily["close"].shift(1)
    tr1 = daily["high"] - daily["low"]
    tr2 = (daily["high"] - prev_close).abs()
    tr3 = (daily["low"] - prev_close).abs()
    daily_tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # ATR y SMA calculados SOLO con días anteriores ya cerrados (shift(1))
    atr_daily = daily_tr.rolling(atr_len, min_periods=atr_len).mean().shift(1)
    sma_daily = daily["close"].rolling(ma_len, min_periods=ma_len).mean().shift(1)

    prev_close_map = prev_close.reindex(day_key).to_numpy()
    atr_map = atr_daily.reindex(day_key).to_numpy()
    sma_map = sma_daily.reindex(day_key).to_numpy()

    # rango verdadero de la sesión EN CURSO, acumulado hasta la barra actual
    grp = df.groupby(day_key)
    day_high_so_far = grp["high"].cummax().to_numpy()
    day_low_so_far = grp["low"].cummin().to_numpy()

    tr_a = day_high_so_far - day_low_so_far
    tr_b = np.abs(day_high_so_far - prev_close_map)
    tr_c = np.abs(day_low_so_far - prev_close_map)
    session_range = np.nanmax(np.vstack([tr_a, tr_b, tr_c]), axis=0)

    with np.errstate(invalid="ignore", divide="ignore"):
        range_ratio = session_range / atr_map

    out = pd.DataFrame(
        {
            "close_flag": close_flag,
            "open_flag": open_flag,
            "daily_sma": pd.Series(sma_map, index=idx),
            "daily_atr": pd.Series(atr_map, index=idx),
            "session_range": pd.Series(session_range, index=idx),
            "range_ratio": pd.Series(range_ratio, index=idx),
        },
        index=idx,
    )
    return out


def generate_signals(df, atr_len, atr_mult, ma_len, hold_bars):
    ind = indicators(df, atr_len, atr_mult, ma_len, hold_bars)
    hold_bars_i = max(int(round(hold_bars)), 1)

    is_close_bar = ind["close_flag"] > 0.5
    trend_ok = df["close"] > ind["daily_sma"]
    vol_ok = ind["range_ratio"] <= atr_mult
    valid = ind["daily_sma"].notna() & ind["daily_atr"].notna() & ind["range_ratio"].notna()

    entries = (is_close_bar & trend_ok & vol_ok & valid).fillna(False).astype(bool)

    # salida incondicional por tiempo: hold_bars barras después de la entrada
    # (aprox. la reapertura de la sesión de contado de EE.UU.)
    exits = entries.shift(hold_bars_i, fill_value=False).astype(bool)

    return entries, exits