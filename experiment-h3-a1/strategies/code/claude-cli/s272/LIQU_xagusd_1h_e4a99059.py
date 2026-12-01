import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 8, "int"),
    "drop_mult": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "decay_frac": (0.3, 1.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_down, drop_mult, atr_n, decay_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True range y ATR (usando solo barras ya cerradas)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Secuencia de cierres descendentes consecutivos
    down_bar = (close < prev_close).astype(int)

    def _consec(s):
        out = np.zeros(len(s), dtype=int)
        run = 0
        vals = s.values
        for i in range(len(vals)):
            if vals[i] == 1:
                run += 1
            else:
                run = 0
            out[i] = run
        return pd.Series(out, index=s.index)

    consec_down = _consec(down_bar)

    # Retorno acumulado de las últimas n_down barras
    cum_ret_n = close / close.shift(n_down) - 1.0

    # Volumen de tics (proxy: columna volume) vs media reciente de 20 barras (excluyendo la barra actual)
    vol_ma20 = volume.shift(1).rolling(20, min_periods=20).mean()
    vol_ratio = volume / vol_ma20

    return pd.DataFrame(
        {
            "atr": atr,
            "consec_down": consec_down,
            "cum_ret_n": cum_ret_n,
            "vol_ratio": vol_ratio,
            "vol_ma20": vol_ma20,
        },
        index=df.index,
    )


def generate_signals(df, n_down, drop_mult, atr_n, decay_frac, hold_max):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, n_down, drop_mult, atr_n, decay_frac, hold_max)

    atr_frac = ind["atr"] / close
    drop_threshold = -drop_mult * atr_frac

    cond_sequence = ind["consec_down"] >= n_down
    cond_drop = ind["cum_ret_n"] < drop_threshold
    cond_decay = ind["vol_ratio"] < decay_frac

    entry_raw = cond_sequence & cond_drop & cond_decay
    entry_raw = entry_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan

    close_vals = close.values
    high_vals = high.values
    entry_signal = entry_raw.values

    for i in range(n):
        if not in_position:
            if entry_signal[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high_vals[i]
        else:
            bars_held = i - entry_idx
            hit_target = close_vals[i] > entry_high
            timed_out = bars_held >= hold_max
            if hit_target or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan

    return entries, exits