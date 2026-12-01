import pandas as pd
import numpy as np
import math

# Parámetros libres (máximo 5)
PARAM_SPACE = {
    "gap_k": (0.3, 2.0, "float"),       # tamaño mínimo del hueco bajista en tsla, en ATR diario aproximado
    "macro_frac": (0.1, 1.0, "float"),  # fracción máxima del hueco de qqq relativo al de tsla para considerarlo "no confirmado"
    "trend_len": (10, 100, "int"),      # longitud de la SMA de tendencia sobre barras de 1h
    "hold_bars": (1, 6, "int"),         # barras máximas de permanencia tras la entrada
    "tp_k": (0.3, 2.0, "float"),        # objetivo de salida anticipada, en ATR de 1h
}

# Longitud fija (no es parámetro libre, no condiciona ninguna señal por sí misma
# más allá de suavizar el ATR; se mantiene constante para no exceder el límite de 5 parámetros)
_ATR_LEN = 14


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _calendar_flags(idx):
    """Devuelve (first_bar_flag, last_bar_flag, dates) como arrays numpy, sin usar
    información futura de PRECIOS: solo la estructura de calendario (fechas de las
    barras), que ya es conocida de antemano en su totalidad."""
    dates_arr = idx.normalize().values
    n = len(dates_arr)

    first_bar = np.zeros(n, dtype=bool)
    first_bar[0] = True
    if n > 1:
        first_bar[1:] = dates_arr[1:] != dates_arr[:-1]

    last_bar = np.zeros(n, dtype=bool)
    last_bar[-1] = True
    if n > 1:
        last_bar[:-1] = dates_arr[:-1] != dates_arr[1:]

    return first_bar, last_bar, dates_arr


def _bars_per_session(dates_arr):
    s = pd.Series(dates_arr)
    counts = s.groupby(s).size()
    if len(counts) == 0:
        return 7
    return max(1, int(round(counts.median())))


def _prev_day_close_map(close_a, dates_arr):
    """Para cada barra, el cierre de la última barra del día anterior (causal:
    usa únicamente información ya cerrada de sesiones pasadas)."""
    s = pd.Series(close_a, index=pd.Index(dates_arr))
    daily_last = s.groupby(level=0).last()
    prev_daily_last = daily_last.shift(1)  # día anterior -> no es información futura
    mapped = pd.Series(dates_arr).map(prev_daily_last).values
    return mapped


def indicators(df_a, df_b, gap_k, macro_frac, trend_len, hold_bars, tp_k):
    df_a = df_a.sort_index()
    df_b = df_b.sort_index().reindex(df_a.index).ffill()

    idx = df_a.index
    first_bar_flag, last_bar_flag, dates_arr = _calendar_flags(idx)
    bars_per_session = _bars_per_session(dates_arr)

    close_a = df_a["close"].values
    open_a = df_a["open"].values
    high_a = df_a["high"].values
    low_a = df_a["low"].values

    open_b = df_b["open"].values

    tr_a = _true_range(df_a)
    atr_1h_a = tr_a.rolling(_ATR_LEN).mean().values
    atr_daily_a = atr_1h_a * math.sqrt(bars_per_session)

    prev_close_a_day = _prev_day_close_map(close_a, dates_arr)
    prev_close_b_day = _prev_day_close_map(open_b * 0 + df_b["close"].values, dates_arr)

    gap_abs_a = open_a - prev_close_a_day
    gap_rel_a = gap_abs_a / prev_close_a_day
    gap_rel_b = (open_b - prev_close_b_day) / prev_close_b_day

    sma_trend_a = df_a["close"].rolling(trend_len).mean().values

    cond_gap = first_bar_flag & (gap_abs_a < -gap_k * atr_daily_a)
    cond_macro = first_bar_flag & (np.abs(gap_rel_b) < macro_frac * np.abs(gap_rel_a))
    cond_absorb = first_bar_flag & (close_a > open_a)
    cond_trend = first_bar_flag & (close_a > sma_trend_a)

    entry_cond = cond_gap & cond_macro & cond_absorb & cond_trend

    out = pd.DataFrame(
        {
            "open_a": open_a,
            "close_a": close_a,
            "high_a": high_a,
            "low_a": low_a,
            "prev_close_a_day": prev_close_a_day,
            "gap_abs_a": gap_abs_a,
            "gap_rel_a": gap_rel_a,
            "gap_rel_b": gap_rel_b,
            "atr_1h_a": atr_1h_a,
            "atr_daily_a": atr_daily_a,
            "sma_trend_a": sma_trend_a,
            "first_bar": first_bar_flag,
            "last_bar": last_bar_flag,
            "cond_gap": cond_gap,
            "cond_macro": cond_macro,
            "cond_absorb": cond_absorb,
            "cond_trend": cond_trend,
            "entry_cond": entry_cond,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, gap_k, macro_frac, trend_len, hold_bars, tp_k):
    ind = indicators(df_a, df_b, gap_k, macro_frac, trend_len, hold_bars, tp_k)

    idx = ind.index
    n = len(idx)

    close_a = ind["close_a"].values
    low_a = ind["low_a"].values
    atr_1h_a = ind["atr_1h_a"].values
    first_bar = ind["first_bar"].values
    last_bar = ind["last_bar"].values
    entry_cond = ind["entry_cond"].values
    dates_arr = idx.normalize().values

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    in_pos = False
    entry_i = -1
    entry_close = np.nan
    entry_atr = np.nan
    first_bar_low = np.nan
    entry_day = None

    for i in range(n):
        if in_pos:
            bars_since_entry = i - entry_i
            day_changed = dates_arr[i] != entry_day
            cur_close = close_a[i]

            tp_hit = False
            if not np.isnan(entry_atr) and entry_atr > 0 and not np.isnan(cur_close):
                tp_hit = (cur_close - entry_close) >= tp_k * entry_atr

            stop_hit = (not np.isnan(first_bar_low)) and (cur_close < first_bar_low)
            timeout_hit = bars_since_entry >= hold_bars
            force_close = last_bar[i] or day_changed

            if tp_hit or stop_hit or timeout_hit or force_close:
                exits_long[i] = True
                in_pos = False
                entry_i = -1
                entry_close = np.nan
                entry_atr = np.nan
                first_bar_low = np.nan
                entry_day = None
        else:
            if first_bar[i] and entry_cond[i] and not last_bar[i]:
                entries_long[i] = True
                in_pos = True
                entry_i = i
                entry_close = close_a[i]
                entry_atr = atr_1h_a[i]
                first_bar_low = low_a[i]
                entry_day = dates_arr[i]

    # Si queda una posición abierta al final de la serie, se cierra en la última barra
    if in_pos and entry_i >= 0:
        exits_long[n - 1] = True

    entries_long_s = pd.Series(entries_long, index=idx)
    exits_long_s = pd.Series(exits_long, index=idx)
    entries_short_s = pd.Series(entries_short, index=idx)
    exits_short_s = pd.Series(exits_short, index=idx)

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s