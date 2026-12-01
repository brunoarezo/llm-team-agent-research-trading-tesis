import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (30, 150, "int"),
    "atr_fast": (5, 20, "int"),
    "atr_slow": (30, 100, "int"),
    "exp_mult": (0.8, 1.5, "float"),
    "atr_mult": (1.5, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, entry_n, atr_fast, atr_slow, exp_mult, atr_mult):
    tr = _true_range(df)

    atr_fast_val = tr.rolling(atr_fast, min_periods=atr_fast).mean()
    atr_slow_val = tr.rolling(atr_slow, min_periods=atr_slow).mean()

    # Máximo de las entry_n barras anteriores, excluyendo la barra actual
    prior_high = df["high"].shift(1).rolling(entry_n, min_periods=entry_n).max()

    expansion_ratio = atr_fast_val / atr_slow_val
    is_expanding = expansion_ratio > exp_mult

    breakout = df["close"] > prior_high

    # Máximo del cierre alcanzado desde una entrada hipotética (para referencia continua),
    # usamos el máximo móvil expandido de forma causal como proxy del "run-up" acumulado
    running_max_close = df["close"].cummax()
    trailing_stop_level = running_max_close - atr_mult * atr_slow_val

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_fast"] = atr_fast_val
    out["atr_slow"] = atr_slow_val
    out["expansion_ratio"] = expansion_ratio
    out["is_expanding"] = is_expanding.astype(float)
    out["prior_high"] = prior_high
    out["breakout"] = breakout.astype(float)
    out["running_max_close"] = running_max_close
    out["trailing_stop_level"] = trailing_stop_level
    return out


def generate_signals(df, entry_n, atr_fast, atr_slow, exp_mult, atr_mult):
    tr = _true_range(df)

    atr_fast_val = tr.rolling(atr_fast, min_periods=atr_fast).mean()
    atr_slow_val = tr.rolling(atr_slow, min_periods=atr_slow).mean()

    prior_high = df["high"].shift(1).rolling(entry_n, min_periods=entry_n).max()

    is_expanding = atr_fast_val > (atr_slow_val * exp_mult)
    breakout = df["close"] > prior_high

    entries = (breakout & is_expanding).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_slow_arr = atr_slow_val.values
    entries_arr = entries.values

    in_position = False
    peak_close = -np.inf

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                peak_close = close[i]
        else:
            if close[i] > peak_close:
                peak_close = close[i]
            atr_val = atr_slow_arr[i]
            if not np.isnan(atr_val):
                stop_level = peak_close - atr_mult * atr_val
                if close[i] < stop_level:
                    exits.iloc[i] = True
                    in_position = False
                    peak_close = -np.inf

    return entries, exits