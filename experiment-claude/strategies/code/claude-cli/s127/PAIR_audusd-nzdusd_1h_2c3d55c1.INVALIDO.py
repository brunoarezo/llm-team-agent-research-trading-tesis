import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Prima de proveer liquidez al rebalanceo AUD/USD vs NZD/USD
# por divergencia de posición-en-rango (no de nivel).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "lo_thr": (0.05, 0.35, "float"),   # umbral bajo de posición-en-rango (cierre pegado al low)
    "hi_thr": (0.65, 0.95, "float"),   # umbral alto de posición-en-rango (cierre pegado al high)
    "atr_n": (5, 30, "int"),           # ventana del ATR usado como filtro de rango material
    "rng_mult": (0.5, 2.5, "float"),   # cuántas veces el ATR debe superar el rango de la barra
    "hold_max": (5, 60, "int"),        # barras máximas de tenencia antes de forzar la salida
}


def _true_range(high, low, close):
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _bar_position(close, high, low):
    rng = (high - low)
    safe_rng = rng.where(rng > 0, np.nan)
    pos = (close - low) / safe_rng
    # barra sin rango (high == low): posición neutra, no informativa
    pos = pos.fillna(0.5)
    return pos, rng


def indicators(df_a, df_b, lo_thr, hi_thr, atr_n, rng_mult):
    close_a, high_a, low_a = df_a["close"], df_a["high"], df_a["low"]
    close_b, high_b, low_b = df_b["close"], df_b["high"], df_b["low"]

    p_a, range_a = _bar_position(close_a, high_a, low_a)
    p_b, range_b = _bar_position(close_b, high_b, low_b)

    tr_a = _true_range(high_a, low_a, close_a)
    tr_b = _true_range(high_b, low_b, close_b)
    atr_a = tr_a.rolling(atr_n, min_periods=atr_n).mean()
    atr_b = tr_b.rolling(atr_n, min_periods=atr_n).mean()

    min_req_a = rng_mult * atr_a
    min_req_b = rng_mult * atr_b

    filter_ok = (range_a > min_req_a) & (range_b > min_req_b)

    cheap_cond = (p_a < lo_thr) & (p_b > hi_thr) & filter_ok   # spread barato -> largo
    expensive_cond = (p_a > hi_thr) & (p_b < lo_thr) & filter_ok  # spread caro -> corto

    out = pd.DataFrame(
        {
            "p_a": p_a,
            "p_b": p_b,
            "range_a": range_a,
            "range_b": range_b,
            "atr_a": atr_a,
            "atr_b": atr_b,
            "min_req_a": min_req_a,
            "min_req_b": min_req_b,
            "filter_ok": filter_ok.astype(float),
            "cheap_cond": cheap_cond.astype(float),
            "expensive_cond": expensive_cond.astype(float),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lo_thr, hi_thr, atr_n, rng_mult, hold_max):
    ind = indicators(df_a, df_b, lo_thr, hi_thr, atr_n, rng_mult)

    close_a = df_a["close"].to_numpy()
    close_b = df_b["close"].to_numpy()
    cheap = ind["cheap_cond"].to_numpy().astype(bool)
    expensive = ind["expensive_cond"].to_numpy().astype(bool)
    valid = ~(np.isnan(ind["atr_a"].to_numpy()) | np.isnan(ind["atr_b"].to_numpy()))

    n = len(df_a.index)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_a = np.nan
    entry_b = np.nan
    entry_idx = -1

    for i in range(n):
        if not valid[i]:
            continue

        if position == 0:
            if cheap[i]:
                position = 1
                entry_a = close_a[i]
                entry_b = close_b[i]
                entry_idx = i
                entries_long[i] = True
            elif expensive[i]:
                position = -1
                entry_a = close_a[i]
                entry_b = close_b[i]
                entry_idx = i
                entries_short[i] = True
        else:
            bars_held = i - entry_idx
            ret_a = close_a[i] / entry_a - 1.0
            ret_b = close_b[i] / entry_b - 1.0

            if position == 1:
                # largo spread: comprado A, vendido B -> favorable si A supera a B
                diff = ret_a - ret_b
                if diff >= 0.0 or bars_held >= hold_max:
                    exits_long[i] = True
                    position = 0
            else:
                # corto spread: vendido A, comprado B -> favorable si B supera a A
                diff = ret_b - ret_a
                if diff >= 0.0 or bars_held >= hold_max:
                    exits_short[i] = True
                    position = 0

    idx = df_a.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )