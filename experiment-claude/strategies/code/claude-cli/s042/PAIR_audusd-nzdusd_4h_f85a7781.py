import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "lookback": (20, 200, "int"),
    "asym": (0.15, 1.2, "float"),
    "max_bars": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df_a, df_b, atr_n, lookback, asym, max_bars):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    tr_a = _true_range(a)
    tr_b = _true_range(b)

    atr_a = tr_a.rolling(atr_n, min_periods=atr_n).mean()
    atr_b = tr_b.rolling(atr_n, min_periods=atr_n).mean()

    # rango normalizado de la barra actual respecto a su propio ATR reciente
    norm_a = tr_a / atr_a
    norm_b = tr_b / atr_b

    asym_diff = norm_a - norm_b  # >0: audusd se expandio mas; <0: nzdusd se expandio mas

    ret_a = np.log(a["close"]) - np.log(a["close"].shift(1))
    ret_b = np.log(b["close"]) - np.log(b["close"].shift(1))

    log_spread = np.log(a["close"]) - np.log(b["close"])
    spread_mean = log_spread.rolling(lookback, min_periods=lookback).mean()
    resid = log_spread - spread_mean

    df = pd.DataFrame(index=idx)
    df["tr_a"] = tr_a
    df["tr_b"] = tr_b
    df["atr_a"] = atr_a
    df["atr_b"] = atr_b
    df["norm_a"] = norm_a
    df["norm_b"] = norm_b
    df["asym_diff"] = asym_diff
    df["ret_a"] = ret_a
    df["ret_b"] = ret_b
    df["log_spread"] = log_spread
    df["spread_mean"] = spread_mean
    df["resid"] = resid
    return df


def generate_signals(df_a, df_b, atr_n, lookback, asym, max_bars):
    ind = indicators(df_a, df_b, atr_n, lookback, asym, max_bars)
    idx = ind.index

    asym_diff = ind["asym_diff"]
    ret_a = ind["ret_a"]
    ret_b = ind["ret_b"]
    resid = ind["resid"]

    valid = asym_diff.notna() & ret_a.notna() & ret_b.notna() & resid.notna()

    # audusd se expandio de forma anormal frente a nzdusd
    a_expanded = valid & (asym_diff > asym)
    # nzdusd se expandio de forma anormal frente a audusd
    b_expanded = valid & (asym_diff < -asym)

    # audusd cayo "sola": su retorno es negativo y claramente mas negativo que el de nzdusd
    a_fell_alone = a_expanded & (ret_a < 0) & (ret_a < ret_b)
    # audusd subio "sola": su retorno es positivo y claramente mas alto que el de nzdusd
    a_rose_alone = a_expanded & (ret_a > 0) & (ret_a > ret_b)

    # caso simetrico con nzdusd como pata idiosincrasica
    b_fell_alone = b_expanded & (ret_b < 0) & (ret_b < ret_a)
    b_rose_alone = b_expanded & (ret_b > 0) & (ret_b > ret_a)

    # spread barato: audusd cayo solo (resid debe confirmar signo negativo) o nzdusd subio solo
    cheap_trigger = (a_fell_alone & (resid < 0)) | (b_rose_alone & (resid < 0))
    # spread caro: audusd subio solo o nzdusd cayo solo
    expensive_trigger = (a_rose_alone & (resid > 0)) | (b_fell_alone & (resid > 0))

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    resid_arr = resid.to_numpy()
    asym_diff_arr = asym_diff.to_numpy()
    cheap_arr = cheap_trigger.to_numpy()
    expensive_arr = expensive_trigger.to_numpy()
    valid_arr = valid.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0
    prev_resid_sign = 0.0

    for i in range(n):
        r = resid_arr[i]
        ad = asym_diff_arr[i]
        v = valid_arr[i]

        if position == 0:
            if v and cheap_arr[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
                prev_resid_sign = np.sign(r) if not math.isnan(r) else 0.0
            elif v and expensive_arr[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
                prev_resid_sign = np.sign(r) if not math.isnan(r) else 0.0
        elif position == 1:
            bars_in_pos += 1
            cross_zero = (not math.isnan(r)) and (prev_resid_sign > 0 and r <= 0)
            asym_flip = v and (ad < -asym)
            timeout = bars_in_pos >= max_bars
            if cross_zero or asym_flip or timeout:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
            else:
                if not math.isnan(r) and r != 0:
                    prev_resid_sign = np.sign(r)
        elif position == -1:
            bars_in_pos += 1
            cross_zero = (not math.isnan(r)) and (prev_resid_sign < 0 and r >= 0)
            asym_flip = v and (ad > asym)
            timeout = bars_in_pos >= max_bars
            if cross_zero or asym_flip or timeout:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0
            else:
                if not math.isnan(r) and r != 0:
                    prev_resid_sign = np.sign(r)

    return entries_long, exits_long, entries_short, exits_short