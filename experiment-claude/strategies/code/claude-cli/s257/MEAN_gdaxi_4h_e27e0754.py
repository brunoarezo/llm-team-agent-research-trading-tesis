import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_lenta": (15, 60, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr": (0.5, 2.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, ma_lenta, atr_n, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Media lenta de cierres (fondo)
    ma = close.rolling(ma_lenta).mean()
    ma_shifted = ma.shift(ma_lenta)
    ma_slope_up = ma > ma_shifted

    # ATR clásico (True Range con máximo/mínimo/cierre previo)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Máximo de cierres de las últimas ma_lenta barras (incluye la actual, sin mirar al futuro)
    roll_max_close = close.rolling(ma_lenta).max()

    # Profundidad del retroceso respecto a ese máximo, en unidades de ATR
    drawdown_atr = (roll_max_close - close) / atr

    out = pd.DataFrame(index=df.index)
    out["ma_lenta"] = ma
    out["ma_lenta_shifted"] = ma_shifted
    out["ma_slope_up"] = ma_slope_up.astype(float)
    out["atr"] = atr
    out["roll_max_close"] = roll_max_close
    out["drawdown_atr"] = drawdown_atr
    out["close_above_ma"] = (close > ma).astype(float)
    out["bar_up"] = (close > df["open"]).astype(float)
    return out


def generate_signals(df, ma_lenta, atr_n, k_atr, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(ma_lenta).mean()
    ma_shifted = ma.shift(ma_lenta)
    ma_slope_up = ma > ma_shifted

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    roll_max_close = close.rolling(ma_lenta).max()
    drawdown_atr = (roll_max_close - close) / atr

    close_above_ma = close > ma
    deep_pullback = drawdown_atr >= k_atr
    bar_up = close > open_

    valid = ma.notna() & ma_shifted.notna() & atr.notna() & roll_max_close.notna() & (atr > 0)

    entries = valid & ma_slope_up & close_above_ma & deep_pullback & bar_up

    # --- Salidas ---
    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_level = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()
    roll_max_arr = roll_max_close.to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = close_arr[i] > target_level
            ma_broken = (not np.isnan(ma_arr[i])) and (close_arr[i] < ma_arr[i])
            timed_out = bars_held >= hold_max

            if recovered or ma_broken or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan
                # Permitir posible nueva entrada en la misma barra de salida si señaliza
                if entries_arr[i]:
                    in_position = True
                    entry_idx = i
                    target_level = roll_max_arr[i]
        else:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                target_level = roll_max_arr[i]

    return entries, exits