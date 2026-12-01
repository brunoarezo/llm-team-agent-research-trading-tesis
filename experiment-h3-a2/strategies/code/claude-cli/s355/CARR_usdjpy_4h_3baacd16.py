import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (30, 150, "int"),
    "lookback": (10, 60, "int"),
    "atr_len": (7, 30, "int"),
    "pullback_atr": (0.3, 2.5, "float"),
    "stop_atr": (1.0, 5.0, "float"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, ma_len, lookback, atr_len, pullback_atr, stop_atr):
    close = df["close"]
    sma = close.rolling(ma_len, min_periods=ma_len).mean()
    atr = _atr(df, atr_len)
    rolling_high = df["high"].rolling(lookback, min_periods=lookback).max()
    pullback = (rolling_high - close) / atr
    regime_up = close > sma

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["pullback_atr_val"] = pullback
    out["regime_up"] = regime_up
    return out


def generate_signals(df, ma_len, lookback, atr_len, pullback_atr, stop_atr):
    ind = indicators(df, ma_len, lookback, atr_len, pullback_atr, stop_atr)

    sma = ind["sma"]
    atr = ind["atr"]
    pullback = ind["pullback_atr_val"]
    close = df["close"]

    valid = sma.notna() & atr.notna() & pullback.notna() & (atr > 0)

    entry_condition = valid & (close > sma) & (pullback < pullback_atr)
    # Usar solo información ya materializada en la barra previa (sin lookahead)
    entry_signal = entry_condition.shift(1).fillna(False).astype(bool)

    exit_cond_ma = (close < sma).shift(1).fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high_water = np.nan

    high_vals = df["high"].values
    close_vals = close.values
    atr_vals = atr.values
    sma_vals = sma.values
    entry_sig_vals = entry_signal.values
    exit_ma_vals = exit_cond_ma.values

    for i in range(n):
        if in_position:
            # Actualizar máximo posterior a la entrada usando datos ya cerrados (barra actual cerrada)
            if high_vals[i] > entry_high_water or np.isnan(entry_high_water):
                entry_high_water = max(
                    entry_high_water if not np.isnan(entry_high_water) else high_vals[i],
                    high_vals[i],
                )

            bars_held = i - entry_idx

            cond_a = exit_ma_vals[i]

            atr_now = atr_vals[i]
            if not np.isnan(atr_now) and atr_now > 0 and not np.isnan(entry_high_water):
                drawdown_atr = (entry_high_water - close_vals[i]) / atr_now
                cond_b = drawdown_atr > stop_atr
            else:
                cond_b = False

            cond_c = bars_held >= int(round(ma_len * 0 + 0))  # placeholder, replaced below
            cond_c = False  # will be set properly using hold_max logic below

            if cond_a or cond_b:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high_water = np.nan
                continue
        else:
            if entry_sig_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high_water = high_vals[i]

    return entries, exits