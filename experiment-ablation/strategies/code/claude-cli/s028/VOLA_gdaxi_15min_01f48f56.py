import pandas as pd
import numpy as np

PARAM_SPACE = {
    "P": (4, 24, "int"),          # barras de 15min que forman el rango previo a la apertura
    "C": (0.2, 1.5, "float"),     # multiplicador de compresion vs ATR diario equivalente
    "R": (0.5, 3.0, "float"),     # objetivo en multiplos de la amplitud del rango previo
    "T": (4, 40, "int"),          # barras maximas en posicion (salida por tiempo)
    "vol_mult": (0.8, 2.0, "float"),  # multiplicador sobre la media de volumen de 100 barras
}

OPEN_TIME = pd.Timestamp("09:00").time()  # apertura del contado aleman (Xetra)


def _session_day(df):
    return pd.Series(df.index.normalize(), index=df.index)


def _pre_open_mask(df):
    times = pd.Series(df.index.time, index=df.index)
    pre_open = times < OPEN_TIME
    return pre_open


def indicators(df, P, C, R, T, vol_mult):
    day = _session_day(df)
    pre_open = _pre_open_mask(df)
    post_open = ~pre_open

    # --- rango previo a la apertura (causal: solo barras pre-apertura del mismo dia) ---
    high_pre = df["high"].where(pre_open)
    low_pre = df["low"].where(pre_open)

    high_pre_roll = high_pre.groupby(day, group_keys=False).apply(
        lambda s: s.rolling(P, min_periods=P).max()
    )
    low_pre_roll = low_pre.groupby(day, group_keys=False).apply(
        lambda s: s.rolling(P, min_periods=P).min()
    )

    # solo se confia en el valor calculado durante la fase pre-apertura,
    # luego se congela (ffill) para el resto de la sesion del mismo dia
    pre_range_high = high_pre_roll.where(pre_open).groupby(day).ffill()
    pre_range_low = low_pre_roll.where(pre_open).groupby(day).ffill()

    range_amplitude = pre_range_high - pre_range_low

    # --- ATR "diario equivalente" calculado con dias YA CERRADOS (sin leakage intradia) ---
    daily_open = df["open"].resample("D").first()
    daily_high = df["high"].resample("D").max()
    daily_low = df["low"].resample("D").min()
    daily_close = df["close"].resample("D").last()
    daily = pd.DataFrame(
        {"open": daily_open, "high": daily_high, "low": daily_low, "close": daily_close}
    ).dropna()

    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(20, min_periods=20).mean()
    # shift(1): en el dia D solo se conoce el ATR calculado hasta el cierre de D-1
    atr_daily_prev = atr_daily.shift(1)
    atr_daily_prev.index = atr_daily_prev.index.normalize()
    atr_by_day = atr_daily_prev.to_dict()
    atr_bar = day.map(atr_by_day)

    # --- filtro de volumen: media de las 100 barras ANTERIORES (sin incluir la actual) ---
    vol_avg = df["volume"].rolling(100, min_periods=100).mean().shift(1)

    target_level = pre_range_high + R * range_amplitude
    compression_ok = (range_amplitude < (C * atr_bar)).astype(float)
    volume_ok = (df["volume"] > (vol_mult * vol_avg)).astype(float)
    breakout_now = (df["close"] > pre_range_high).astype(float)

    out = pd.DataFrame(index=df.index)
    out["pre_range_high"] = pre_range_high
    out["pre_range_low"] = pre_range_low
    out["range_amplitude"] = range_amplitude
    out["atr_bar"] = atr_bar
    out["vol_avg"] = vol_avg
    out["target_level"] = target_level
    out["compression_ok"] = compression_ok
    out["volume_ok"] = volume_ok
    out["breakout_now"] = breakout_now
    out["post_open"] = post_open.astype(float)
    return out


def generate_signals(df, P, C, R, T, vol_mult):
    day = _session_day(df)
    ind = indicators(df, P, C, R, T, vol_mult)

    post_open = ind["post_open"] > 0.5
    compression_ok = ind["compression_ok"] > 0.5
    breakout_now = ind["breakout_now"] > 0.5
    volume_ok = ind["volume_ok"] > 0.5
    range_known = ind["pre_range_high"].notna() & ind["pre_range_low"].notna()

    cond = post_open & compression_ok & breakout_now & volume_ok & range_known

    # solo la PRIMERA barra del dia que cumple todas las condiciones dispara la entrada
    entries = cond & (cond.groupby(day).cumsum() == 1)
    entries = entries.fillna(False).astype(bool)

    # --- salidas ---
    target_hit = df["close"] >= ind["target_level"]
    stop_hit = df["close"] < ind["pre_range_low"]

    n = len(df)
    idx_arr = np.arange(n)
    entry_idx = pd.Series(np.where(entries.values, idx_arr, np.nan), index=df.index)
    entry_idx = entry_idx.ffill()
    bars_since_entry = idx_arr - entry_idx.values
    has_entry = entry_idx.notna().values
    time_exit = pd.Series((bars_since_entry >= T) & has_entry, index=df.index)

    exits = (target_hit | stop_hit | time_exit) & range_known
    exits = exits.fillna(False).astype(bool)

    return entries, exits