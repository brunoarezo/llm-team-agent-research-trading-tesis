import numpy as np
import pandas as pd

# --- Constantes estructurales (no forman parte de la rejilla de optimización) ---
# Nº de sesiones europeas usadas como historia para la mediana de amplitud del
# hueco de apertura. No es un parámetro libre: fija la memoria del filtro de
# amplitud, no el "cuándo" opera la estrategia.
_RANGE_HIST_SESSIONS = 20

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "gap_k": (0.1, 2.0, "float"),
    "sma_largo": (50, 300, "int"),
    "hold_bars": (1, 8, "int"),
    "tp_sl_mult": (0.5, 5.0, "float"),
}


def _session_layout(df):
    """Detecta, sin usar ninguna hora fija arbitraria del huso horario del
    dataset, la primera barra de cada sesión (cambio de fecha de calendario
    respecto a la barra anterior) y la última barra de esa misma sesión
    (la barra justo anterior a la apertura de la sesión siguiente, o el
    final de los datos si es la última sesión disponible)."""
    day = pd.Series(df.index.date, index=df.index)
    first_bar_mask = (day != day.shift(1))
    first_bar_mask.iloc[0] = True

    n = len(df)
    start_positions = np.flatnonzero(first_bar_mask.values)
    end_positions = np.empty(n, dtype=np.int64)
    for k in range(len(start_positions)):
        s = start_positions[k]
        e = (start_positions[k + 1] - 1) if (k + 1) < len(start_positions) else (n - 1)
        end_positions[s:e + 1] = e

    return first_bar_mask, end_positions


def _core(df, atr_n, gap_k, sma_largo):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    # ATR "de barras cerradas anteriores": estrictamente previo a la barra actual.
    atr_prior = atr.shift(1)

    sma_trend = close.rolling(sma_largo, min_periods=sma_largo).mean()

    bar_return = (close - open_) / open_
    range_hl = high - low

    first_bar_mask, session_end_pos = _session_layout(df)

    # Mediana histórica de la amplitud de la barra de apertura, usando solo
    # sesiones ANTERIORES (shift(1) sobre la serie compacta de primeras barras).
    fb_range = range_hl.where(first_bar_mask)
    fb_range_compact = fb_range.dropna()
    fb_median_compact = (
        fb_range_compact.rolling(_RANGE_HIST_SESSIONS, min_periods=_RANGE_HIST_SESSIONS)
        .median()
        .shift(1)
    )
    range_median_hist = fb_median_compact.reindex(df.index)

    return {
        "atr": atr,
        "atr_prior": atr_prior,
        "sma_trend": sma_trend,
        "bar_return": bar_return,
        "range_hl": range_hl,
        "range_median_hist": range_median_hist,
        "first_bar_mask": first_bar_mask,
        "session_end_pos": session_end_pos,
    }


def indicators(df, atr_n, gap_k, sma_largo, hold_bars, tp_sl_mult):
    c = _core(df, atr_n, gap_k, sma_largo)
    close = df["close"]

    gap_threshold_pct = gap_k * (c["atr_prior"] / close)
    tp_threshold_pct = tp_sl_mult * (c["atr_prior"] / close)
    sl_threshold_pct = -tp_sl_mult * (c["atr_prior"] / close)

    out = pd.DataFrame(index=df.index)
    out["atr_prior"] = c["atr_prior"]
    out["sma_trend"] = c["sma_trend"]
    out["bar_return"] = c["bar_return"]
    out["range_hl"] = c["range_hl"]
    out["range_median_hist"] = c["range_median_hist"]
    out["gap_threshold_pct"] = gap_threshold_pct
    out["tp_threshold_pct"] = tp_threshold_pct
    out["sl_threshold_pct"] = sl_threshold_pct
    out["first_bar_of_session"] = c["first_bar_mask"].astype(float)
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, atr_n, gap_k, sma_largo, hold_bars, tp_sl_mult):
    c = _core(df, atr_n, gap_k, sma_largo)
    close = df["close"].values
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    first_bar_mask = c["first_bar_mask"].values
    bar_return = c["bar_return"].values
    atr_prior = c["atr_prior"].values
    sma_trend = c["sma_trend"].values
    range_hl = c["range_hl"].values
    range_median_hist = c["range_median_hist"].values
    session_end_pos = c["session_end_pos"]

    gap_thr = gap_k * (atr_prior / close)

    for i in range(n):
        if not first_bar_mask[i]:
            continue

        # (a) hueco bajista significativo
        cond_a = (bar_return[i] < 0.0) and (abs(bar_return[i]) > gap_thr[i])
        # (b) filtro de tendencia estructural
        cond_b = close[i] > sma_trend[i] if not np.isnan(sma_trend[i]) else False
        # (c) filtro de amplitud
        cond_c = (
            range_hl[i] > range_median_hist[i]
            if not np.isnan(range_median_hist[i])
            else False
        )

        if not (cond_a and cond_b and cond_c):
            continue

        end_pos = session_end_pos[i]
        if end_pos <= i:
            # No queda ninguna barra cerrada dentro de la sesión para salir: se descarta.
            continue

        entries.iloc[i] = True

        entry_price = close[i]
        entry_atr = atr_prior[i] if not np.isnan(atr_prior[i]) else 0.0
        tp_level = tp_sl_mult * (entry_atr / entry_price) if entry_atr > 0 else np.inf
        sl_level = -tp_sl_mult * (entry_atr / entry_price) if entry_atr > 0 else -np.inf

        max_hold_pos = min(i + hold_bars, end_pos)
        exit_pos = None
        for j in range(i + 1, max_hold_pos + 1):
            cum_ret = (close[j] - entry_price) / entry_price
            if cum_ret >= tp_level or cum_ret <= sl_level:
                exit_pos = j
                break
            if j == end_pos:
                exit_pos = j
                break
            if j == i + hold_bars:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = max_hold_pos

        exits.iloc[exit_pos] = True

    return entries, exits