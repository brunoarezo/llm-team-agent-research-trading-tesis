import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 120, "int"),
    "imp_n": (5, 40, "int"),
    "donchian_n": (10, 80, "int"),
    "donchian_exit": (5, 50, "int"),
    "chand_atr": (2.0, 6.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df_a, df_b, ma_n, imp_n, donchian_n, donchian_exit, chand_atr):
    a = df_a.reindex(df_b.index).copy() if len(df_a) != len(df_b) or not df_a.index.equals(df_b.index) else df_a.copy()
    b = df_b.copy()
    idx = a.index.intersection(b.index)
    a = a.loc[idx]
    b = b.loc[idx]

    close_a = a["close"]
    close_b = b["close"]

    ma_a = close_a.rolling(ma_n, min_periods=ma_n).mean()
    ret_a = close_a.pct_change(imp_n)
    ret_b = close_b.pct_change(imp_n)

    donchian_high = a["high"].rolling(donchian_n, min_periods=donchian_n).max().shift(1)
    donchian_low = a["low"].rolling(donchian_exit, min_periods=donchian_exit).min().shift(1)

    tr = _true_range(a)
    atr14 = tr.rolling(14, min_periods=14).mean()

    running_max = close_a.cummax()
    chandelier_stop = running_max - chand_atr * atr14

    out = pd.DataFrame(index=idx)
    out["close_a"] = close_a
    out["close_b"] = close_b
    out["ma_a"] = ma_a
    out["ret_a_imp"] = ret_a
    out["ret_b_imp"] = ret_b
    out["donchian_high_prev"] = donchian_high
    out["donchian_low_prev"] = donchian_low
    out["atr14"] = atr14
    out["running_max_a"] = running_max
    out["chandelier_stop"] = chandelier_stop
    return out


def generate_signals(df_a, df_b, ma_n, imp_n, donchian_n, donchian_exit, chand_atr):
    ind = indicators(df_a, df_b, ma_n, imp_n, donchian_n, donchian_exit, chand_atr)

    close_a = ind["close_a"]
    ma_a = ind["ma_a"]
    ret_a = ind["ret_a_imp"]
    ret_b = ind["ret_b_imp"]
    donchian_high_prev = ind["donchian_high_prev"]
    donchian_low_prev = ind["donchian_low_prev"]
    chandelier_stop = ind["chandelier_stop"]

    valid = (
        ma_a.notna()
        & ret_a.notna()
        & ret_b.notna()
        & donchian_high_prev.notna()
        & donchian_low_prev.notna()
        & chandelier_stop.notna()
    )

    long_entry_cond = (
        (close_a > ma_a)
        & (ret_a > 0)
        & (ret_b > 0)
        & (close_a > donchian_high_prev)
        & valid
    )

    exit_breakout = close_a < donchian_low_prev
    exit_sibling_fail = ret_b < 0
    exit_chandelier = close_a < chandelier_stop

    long_exit_cond = (exit_breakout | exit_sibling_fail | exit_chandelier) & valid

    entradas_largo = long_entry_cond.fillna(False)
    salidas_largo = long_exit_cond.fillna(False)

    # Estrategia solo-largo del spread: nunca se entra en corto.
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    # Garantizar exclusividad: una entrada larga no puede coincidir con una salida larga
    # en la misma barra (prioridad a la salida, que representa pérdida de confirmación/estructura).
    conflict = entradas_largo & salidas_largo
    entradas_largo = entradas_largo & ~conflict

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto