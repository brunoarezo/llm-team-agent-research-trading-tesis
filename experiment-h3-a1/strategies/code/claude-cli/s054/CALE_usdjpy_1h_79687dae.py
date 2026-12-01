import pandas as pd
import numpy as np

PARAM_SPACE = {
    "RET_MIN": (0.05, 0.6, "float"),
    "K": (1.0, 4.0, "float"),
    "STOP_ATR": (0.3, 3.0, "float"),
    "ATR_PERIOD": (5, 30, "int"),
}

_DAILY_ATR_PERIOD = 20  # ATR(20) diario, fijo por definición de la idea


def _compute(df, RET_MIN, K, STOP_ATR, ATR_PERIOD):
    hour = pd.Series(df.index.hour, index=df.index)
    date = pd.Series(df.index.normalize(), index=df.index)

    # ---- ATR de barra (horario), estrictamente causal ----
    prev_close_h = df["close"].shift(1)
    tr_h = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close_h).abs(),
        (df["low"] - prev_close_h).abs(),
    ], axis=1).max(axis=1)
    hourly_atr = tr_h.rolling(window=ATR_PERIOD, min_periods=ATR_PERIOD).mean()

    # ---- ATR(20) diario, construido con barras diarias agregadas ----
    daily_high = df["high"].groupby(date).max()
    daily_low = df["low"].groupby(date).min()
    daily_close = df["close"].groupby(date).last()
    prev_daily_close = daily_close.shift(1)
    tr_d = pd.concat([
        daily_high - daily_low,
        (daily_high - prev_daily_close).abs(),
        (daily_low - prev_daily_close).abs(),
    ], axis=1).max(axis=1)
    daily_atr = tr_d.rolling(window=_DAILY_ATR_PERIOD, min_periods=_DAILY_ATR_PERIOD).mean()

    # ---- Retorno de la sesión americana del día previo (close 13:00 -> close 21:00 UTC) ----
    mask13 = hour == 13
    mask21 = hour == 21
    close13_by_day = df.loc[mask13, "close"].groupby(date[mask13]).first()
    close21_by_day = df.loc[mask21, "close"].groupby(date[mask21]).first()
    range21_by_day = (df.loc[mask21, "high"] - df.loc[mask21, "low"]).groupby(date[mask21]).first()
    atr21_by_day = hourly_atr.loc[mask21].groupby(date[mask21]).first()
    us_return_by_day = close21_by_day - close13_by_day

    # Estos valores del "día previo" quedan disponibles por completo antes de
    # la barra 00:00 UTC del día siguiente: se alinean ahí, nunca al revés.
    prev_day = date - pd.Timedelta(days=1)
    us_return_aligned = us_return_by_day.reindex(prev_day.to_numpy()).to_numpy()
    daily_atr_aligned = daily_atr.reindex(prev_day.to_numpy()).to_numpy()
    range21_aligned = range21_by_day.reindex(prev_day.to_numpy()).to_numpy()
    atr21_aligned = atr21_by_day.reindex(prev_day.to_numpy()).to_numpy()

    # ---- Condiciones de entrada, solo evaluables en la barra 00:00 UTC ----
    cond_hour0 = (hour == 0).to_numpy()
    cond_ret_pos = us_return_aligned > 0
    cond_ret_min = us_return_aligned > (RET_MIN * daily_atr_aligned)
    cond_range_ok = range21_aligned < (K * atr21_aligned)

    entries_arr = cond_hour0 & cond_ret_pos & cond_ret_min & cond_range_ok
    entries = pd.Series(entries_arr, index=df.index).fillna(False)

    # ---- Stop referido al mínimo y ATR de la propia barra de entrada ----
    entry_low_series = df["low"].where(entries)
    entry_atr_series = hourly_atr.where(entries)
    entry_low_by_day = entry_low_series.groupby(date).first()
    entry_atr_by_day = entry_atr_series.groupby(date).first()
    entry_low_aligned = entry_low_by_day.reindex(date.to_numpy()).to_numpy()
    entry_atr_aligned = entry_atr_by_day.reindex(date.to_numpy()).to_numpy()
    stop_level = entry_low_aligned - STOP_ATR * entry_atr_aligned

    cond_holding_window = ((hour >= 1) & (hour <= 7)).to_numpy()
    cond_stop = (df["low"].to_numpy() < stop_level) & cond_holding_window
    cond_time_exit = (hour == 7).to_numpy()

    exits = pd.Series(cond_stop | cond_time_exit, index=df.index).fillna(False)

    return {
        "us_return_aligned": pd.Series(us_return_aligned, index=df.index),
        "daily_atr_aligned": pd.Series(daily_atr_aligned, index=df.index),
        "hourly_atr": hourly_atr,
        "range21_aligned": pd.Series(range21_aligned, index=df.index),
        "atr21_aligned": pd.Series(atr21_aligned, index=df.index),
        "stop_level": pd.Series(stop_level, index=df.index),
        "entries": entries,
        "exits": exits,
    }


def indicators(df, RET_MIN, K, STOP_ATR, ATR_PERIOD):
    feats = _compute(df, RET_MIN, K, STOP_ATR, ATR_PERIOD)
    out = pd.DataFrame(index=df.index)
    out["us_session_return"] = feats["us_return_aligned"]
    out["daily_atr"] = feats["daily_atr_aligned"]
    out["hourly_atr"] = feats["hourly_atr"]
    out["last_us_bar_range"] = feats["range21_aligned"]
    out["last_us_bar_atr"] = feats["atr21_aligned"]
    out["ret_threshold"] = RET_MIN * feats["daily_atr_aligned"]
    out["range_threshold"] = K * feats["atr21_aligned"]
    out["stop_level"] = feats["stop_level"]
    return out


def generate_signals(df, RET_MIN, K, STOP_ATR, ATR_PERIOD):
    feats = _compute(df, RET_MIN, K, STOP_ATR, ATR_PERIOD)
    return feats["entries"], feats["exits"]