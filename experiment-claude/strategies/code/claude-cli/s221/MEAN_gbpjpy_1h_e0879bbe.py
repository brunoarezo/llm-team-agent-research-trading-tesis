import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (3, 12, "int"),
    "ext_atr": (1.0, 4.0, "float"),
    "close_pos": (0.15, 0.45, "float"),
    "trend_n": (50, 300, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}

# parámetros fijos internos (no libres, no afectan al contrato)
_ATR_N = 14
_HOLD_MAX = 48


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, k, ext_atr, close_pos, trend_n, stop_atr):
    atr = _atr(df, _ATR_N)
    # ATR medido en la barra previa al inicio de la secuencia de k barras
    atr_ref = atr.shift(k)

    # retorno acumulado de las últimas k barras (close actual vs close de hace k barras)
    ret_k = df["close"] - df["close"].shift(k)
    ret_k_atr = ret_k / atr_ref

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos_val = (df["close"] - df["low"]) / rng

    sma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_ref"] = atr_ref
    out["ret_k"] = ret_k
    out["ret_k_atr"] = ret_k_atr
    out["close_pos_val"] = close_pos_val
    out["sma_trend"] = sma_trend
    out["extension_ok"] = ret_k_atr < -ext_atr
    out["close_pos_ok"] = close_pos_val < close_pos
    out["trend_ok"] = df["close"] > sma_trend
    return out


def generate_signals(df, k, ext_atr, close_pos, trend_n, stop_atr):
    ind = indicators(df, k, ext_atr, close_pos, trend_n, stop_atr)

    raw_entry = (
        ind["extension_ok"]
        & ind["close_pos_ok"]
        & ind["trend_ok"]
        & ind["atr_ref"].notna()
        & ind["sma_trend"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    atr_vals = ind["atr"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                atr_i = atr_vals[i]
                if not np.isnan(atr_i):
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    entry_high = high[i]
                    stop_level = close[i] - stop_atr * atr_i
        else:
            bars_held = i - entry_idx
            hit_target = close[i] > entry_high
            hit_stop = close[i] < stop_level
            hit_time = bars_held >= _HOLD_MAX
            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                stop_level = np.nan

    return entries, exits