import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (3, 15, "int"),
    "n_largo": (60, 200, "int"),
    "pct_umbral": (5.0, 40.0, "float"),
    "hold_bars": (3, 20, "int"),
    "exp_mult": (1.2, 3.0, "float"),
}


def indicators(df, n_corto, n_largo, pct_umbral, hold_bars, exp_mult):
    rng = df["high"] - df["low"]

    # R: rango medio de las ultimas n_corto barras (causal, incluye la barra actual)
    R = rng.rolling(n_corto, min_periods=n_corto).mean()

    # umbral: percentil pct_umbral de R sobre las ultimas n_largo barras (causal)
    threshold = R.rolling(n_largo, min_periods=n_largo).quantile(pct_umbral / 100.0)

    # grado de contraccion: positivo cuando R esta por debajo del umbral
    contraction_score = threshold - R

    body = df["close"] - df["open"]

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["R"] = R
    out["threshold"] = threshold
    out["contraction_score"] = contraction_score
    out["body"] = body
    return out


def generate_signals(df, n_corto, n_largo, pct_umbral, hold_bars, exp_mult):
    ind = indicators(df, n_corto, n_largo, pct_umbral, hold_bars, exp_mult)

    rng = ind["range"].to_numpy()
    R = ind["R"].to_numpy()
    contraction_ok = (ind["contraction_score"] > 0).to_numpy()
    bullish = (ind["body"] > 0).to_numpy()

    signal = contraction_ok & bullish
    # NaN al inicio de los rolling ya se resuelven a False en las comparaciones anteriores
    signal = np.where(np.isnan(ind["R"].to_numpy()) | np.isnan(ind["threshold"].to_numpy()), False, signal)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    i = 0
    while i < n:
        if (not in_position) and (i + 1 < n) and signal[i]:
            entry_i = i + 1
            entries[entry_i] = True
            R_at_signal = R[i]

            exit_i = min(entry_i + hold_bars, n - 1)
            if entry_i >= n - 1:
                exit_i = entry_i
            else:
                found = False
                limit = min(entry_i + hold_bars, n - 1)
                for j in range(entry_i + 1, limit + 1):
                    if rng[j] > exp_mult * R_at_signal:
                        exit_i = j
                        found = True
                        break
                if not found:
                    exit_i = limit

            exits[exit_i] = True
            in_position = True
            i = exit_i + 1
        else:
            in_position = False
            i += 1

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)
    return entries, exits