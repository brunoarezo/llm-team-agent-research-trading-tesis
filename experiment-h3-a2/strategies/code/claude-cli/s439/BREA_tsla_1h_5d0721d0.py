import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "compress_len": (5, 40, "int"),
    "compress_q": (0.1, 0.7, "float"),
    "buffer_atr": (0.0, 0.5, "float"),
    "hold_bars": (2, 15, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _daily_context(df, compress_len, compress_q):
    """Construye, sin usar información futura, las series diarias
    (máximo/mínimo/cierre del día anterior ya cerrado, rango relativo
    R_prev y el umbral de compresión) y las proyecta sobre el índice
    horario."""
    day_key = df.index.normalize()

    daily_high = df["high"].groupby(day_key).max()
    daily_low = df["low"].groupby(day_key).min()
    daily_close = df["close"].groupby(day_key).last()

    # Día anterior ya cerrado (shift(1) sobre la serie DIARIA, no sobre la horaria)
    prev_day_high = daily_high.shift(1)
    prev_day_low = daily_low.shift(1)
    prev_day_close = daily_close.shift(1)

    r_prev = (prev_day_high - prev_day_low) / prev_day_close

    # Cuantil de compresión calculado solo con información de días anteriores
    # ya disponible (r_prev de hoy ya depende solo del día anterior cerrado).
    compress_threshold = r_prev.rolling(compress_len, min_periods=compress_len).quantile(compress_q)

    # Proyección de las series diarias sobre el índice horario original
    prev_day_high_h = prev_day_high.reindex(day_key).to_numpy()
    r_prev_h = r_prev.reindex(day_key).to_numpy()
    compress_threshold_h = compress_threshold.reindex(day_key).to_numpy()

    prev_day_high_h = pd.Series(prev_day_high_h, index=df.index)
    r_prev_h = pd.Series(r_prev_h, index=df.index)
    compress_threshold_h = pd.Series(compress_threshold_h, index=df.index)

    return prev_day_high_h, r_prev_h, compress_threshold_h, day_key


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, compress_len, compress_q, buffer_atr, hold_bars, stop_atr):
    prev_day_high, r_prev, compress_threshold, day_key = _daily_context(
        df, compress_len, compress_q
    )
    atr = _atr(df, 14)

    is_compressed = (r_prev < compress_threshold).astype(float)
    entry_level = prev_day_high * (1.0 + buffer_atr * atr / df["close"])
    target_level = prev_day_high + 2.0 * stop_atr * atr

    out = pd.DataFrame(
        {
            "prev_day_high": prev_day_high,
            "r_prev": r_prev,
            "compress_threshold": compress_threshold,
            "is_compressed": is_compressed,
            "atr": atr,
            "entry_level": entry_level,
            "target_level": target_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, compress_len, compress_q, buffer_atr, hold_bars, stop_atr):
    ind = indicators(df, compress_len, compress_q, buffer_atr, hold_bars, stop_atr)
    day_key = df.index.normalize()

    close = df["close"].to_numpy()
    prev_day_high = ind["prev_day_high"].to_numpy()
    entry_level = ind["entry_level"].to_numpy()
    target_level = ind["target_level"].to_numpy()
    is_compressed = ind["is_compressed"].to_numpy()
    atr = ind["atr"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = (
        ~np.isnan(entry_level)
        & ~np.isnan(prev_day_high)
        & ~np.isnan(atr)
        & ~np.isnan(is_compressed)
    )

    raw_breakout = valid & (is_compressed > 0.5) & (close > entry_level)

    day_codes = day_key.to_numpy()
    traded_today = set()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan
    target_price = np.nan

    for i in range(n):
        if in_position:
            bars_elapsed = i - entry_idx
            hit_stop = close[i] < stop_price
            hit_target = close[i] >= target_price
            time_exit = bars_elapsed >= hold_bars
            if hit_stop or hit_target or time_exit:
                exits[i] = True
                in_position = False
                entry_idx = -1
            continue

        if not raw_breakout[i]:
            continue

        d = day_codes[i]
        if d in traded_today:
            continue

        # Primera ruptura del día ya cerrado(compresión) -> entrada única diaria
        entries[i] = True
        traded_today.add(d)
        in_position = True
        entry_idx = i
        entry_price = close[i]
        stop_price = entry_price - stop_atr * atr[i]
        target_price = target_level[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s