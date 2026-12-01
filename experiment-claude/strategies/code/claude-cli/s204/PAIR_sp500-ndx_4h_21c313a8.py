import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Convención de instrumentos (según "Instrumentos: sp500, ndx"):
#   df_a -> sp500  (pata A: LARGO spread = comprar sp500 / vender ndx)
#   df_b -> ndx    (pata B: LARGO spread = comprar sp500 / vender ndx)
#
# d = ret_ndx(disloc_n) - ret_sp500(disloc_n)
#   d muy negativo -> ndx se quedó muy rezagado frente a sp500 (SPREAD BARATO)
#                   -> comprar ndx / vender sp500 == CORTO el spread (A,B)
#   d muy positivo -> ndx corrió mucho más que sp500 (SPREAD CARO)
#                   -> vender ndx / comprar sp500 == LARGO el spread (A,B)
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "disloc_n": (1, 6, "int"),      # nº de barras 4h que definen "una sesión"
    "std_n": (20, 150, "int"),      # ventana de la desviación típica de d
    "k_entry": (1.0, 3.0, "float"), # múltiplo de std para disparar entrada
    "move_min": (0.5, 3.0, "float"),# múltiplo de ATR% que exige el movimiento de sp500
    "hold_max": (2, 12, "int"),     # barras máximas de tenencia del spread
}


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


def _compute(df_a, df_b, disloc_n, std_n, move_min):
    close_sp = df_a["close"]  # sp500
    close_ndx = df_b["close"]  # ndx

    ret_sp_n = close_sp / close_sp.shift(disloc_n) - 1.0
    ret_ndx_n = close_ndx / close_ndx.shift(disloc_n) - 1.0

    d = ret_ndx_n - ret_sp_n
    d_std = d.rolling(std_n, min_periods=std_n).std()

    tr_sp = _true_range(df_a)
    atr_sp = tr_sp.rolling(std_n, min_periods=std_n).mean()
    atr_pct_sp = atr_sp / close_sp

    # magnitud "normal" esperada para un movimiento de disloc_n barras
    move_threshold = move_min * atr_pct_sp * disloc_n
    move_ok = ret_sp_n.abs() > move_threshold

    out = pd.DataFrame(
        {
            "ret_sp500_n": ret_sp_n,
            "ret_ndx_n": ret_ndx_n,
            "d": d,
            "d_std": d_std,
            "atr_pct_sp500": atr_pct_sp,
            "move_threshold": move_threshold,
            "move_ok": move_ok,
        },
        index=df_a.index,
    )
    return out


def indicators(df_a, df_b, disloc_n, std_n, k_entry, move_min, hold_max):
    ind = _compute(df_a, df_b, disloc_n, std_n, move_min)
    ind["entry_band_upper"] = k_entry * ind["d_std"]
    ind["entry_band_lower"] = -k_entry * ind["d_std"]
    return ind


def generate_signals(df_a, df_b, disloc_n, std_n, k_entry, move_min, hold_max):
    ind = _compute(df_a, df_b, disloc_n, std_n, move_min)

    d = ind["d"]
    upper = k_entry * ind["d_std"]
    lower = -k_entry * ind["d_std"]
    valid = d.notna() & ind["d_std"].notna() & ind["move_ok"].fillna(False)

    raw_long_entry = valid & (d > upper)   # spread caro -> largo el spread (A,B)
    raw_short_entry = valid & (d < lower)  # spread barato -> corto el spread (A,B)

    idx = d.index
    n = len(idx)
    d_vals = d.to_numpy()
    long_raw = raw_long_entry.to_numpy()
    short_raw = raw_short_entry.to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    prev_d = np.nan

    for i in range(n):
        cur_d = d_vals[i]
        just_exited = False

        if state == 1:
            bars_in_pos += 1
            cross_zero = (
                not np.isnan(prev_d)
                and not np.isnan(cur_d)
                and prev_d > 0.0
                and cur_d <= 0.0
            )
            timed_out = bars_in_pos >= hold_max
            if cross_zero or timed_out:
                exits_long[i] = True
                state = 0
                bars_in_pos = 0
                just_exited = True
        elif state == -1:
            bars_in_pos += 1
            cross_zero = (
                not np.isnan(prev_d)
                and not np.isnan(cur_d)
                and prev_d < 0.0
                and cur_d >= 0.0
            )
            timed_out = bars_in_pos >= hold_max
            if cross_zero or timed_out:
                exits_short[i] = True
                state = 0
                bars_in_pos = 0
                just_exited = True

        # Solo se evalua una nueva entrada si estamos planos y no acabamos
        # de cerrar en esta misma barra (evita solapar señales en una barra)
        if state == 0 and not just_exited:
            if long_raw[i]:
                entries_long[i] = True
                state = 1
                bars_in_pos = 0
            elif short_raw[i]:
                entries_short[i] = True
                state = -1
                bars_in_pos = 0

        prev_d = cur_d

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short