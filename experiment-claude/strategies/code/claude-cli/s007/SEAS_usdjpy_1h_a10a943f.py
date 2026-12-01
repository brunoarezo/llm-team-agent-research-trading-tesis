import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "filter_thr": (0.0, 1.0, "float"),
    "lookback_weeks": (10, 60, "int"),
    "hold_bars": (2, 48, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, filter_thr, lookback_weeks, hold_bars, stop_atr):
    # --- identificar semanas usando ISO calendar (independiente de la hora exacta de apertura) ---
    iso = df.index.isocalendar()
    iso_year = iso["year"].to_numpy(dtype=np.int64)
    iso_week = iso["week"].to_numpy(dtype=np.int64)
    combined = iso_year * 100 + iso_week  # monotono creciente con fechas ordenadas
    week_codes, _ = pd.factorize(combined, sort=False)

    week_id = pd.Series(week_codes, index=df.index)
    is_week_start = week_id.ne(week_id.shift(1))
    is_week_start.iloc[0] = False

    # --- cierre semanal (solo agregando barras ya cerradas de cada semana) ---
    weekly_close_by_id = df.groupby(week_codes)["close"].last()
    weekly_ret_by_id = weekly_close_by_id.pct_change()

    min_p = max(4, lookback_weeks // 2)
    weekly_std_by_id = weekly_ret_by_id.rolling(lookback_weeks, min_periods=min_p).std()

    # semana anterior completa (i-1) frente a la semana previa a esa (i-2): ambas ya cerradas
    # al comenzar la semana actual i, para cualquier barra de la semana i.
    prev_week_close = weekly_close_by_id.reindex(week_codes - 1).to_numpy()
    prev2_week_close = weekly_close_by_id.reindex(week_codes - 2).to_numpy()
    prev_week_ret_std = weekly_std_by_id.reindex(week_codes - 1).to_numpy()

    prev_week_close_s = pd.Series(prev_week_close, index=df.index)
    prev2_week_close_s = pd.Series(prev2_week_close, index=df.index)
    prev_week_ret = prev_week_close_s / prev2_week_close_s - 1.0

    prev_week_ret_std_s = pd.Series(prev_week_ret_std, index=df.index).replace(0.0, np.nan)
    ret_zscore = prev_week_ret / prev_week_ret_std_s

    # --- ATR(24) causal ---
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(24, min_periods=24).mean()

    # --- candidata de entrada: primera barra de la semana con retorno previo suficientemente negativo ---
    entries_raw = is_week_start & ret_zscore.notna() & (ret_zscore < -filter_thr)

    entry_price_active = df["close"].where(entries_raw).ffill(limit=hold_bars)
    atr_at_entry_active = atr.where(entries_raw).ffill(limit=hold_bars)
    stop_level = entry_price_active - stop_atr * atr_at_entry_active

    out = pd.DataFrame(index=df.index)
    out["prev_week_ret"] = prev_week_ret
    out["ret_zscore"] = ret_zscore
    out["atr"] = atr
    out["is_week_start"] = is_week_start.astype(float)
    out["entry_price_active"] = entry_price_active
    out["stop_level"] = stop_level
    return out


def generate_signals(df, filter_thr, lookback_weeks, hold_bars, stop_atr):
    ind = indicators(df, filter_thr, lookback_weeks, hold_bars, stop_atr)

    is_week_start = ind["is_week_start"] > 0.5
    entries = (is_week_start & ind["ret_zscore"].notna() & (ind["ret_zscore"] < -filter_thr))
    entries = entries.fillna(False).astype(bool)

    # salida por tiempo: hold_bars barras despues de la entrada
    exit_time = entries.shift(hold_bars, fill_value=False)

    # salida por stop: precio cae stop_atr*ATR por debajo del precio de entrada, dentro de la ventana activa
    active = ind["entry_price_active"].notna()
    stop_hit = active & (df["low"] < ind["stop_level"]) & (~entries)
    stop_hit = stop_hit.fillna(False).astype(bool)

    exits = (exit_time | stop_hit).fillna(False).astype(bool)

    return entries, exits