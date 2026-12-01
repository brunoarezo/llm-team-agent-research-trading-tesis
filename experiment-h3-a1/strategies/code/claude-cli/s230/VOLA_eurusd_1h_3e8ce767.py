import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_atr": (1.0, 3.0, "float"),
    "lower_frac": (0.15, 0.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_atr, k_atr, lower_frac, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(n_atr, min_periods=n_atr).mean()
    atr_prior = atr.shift(1)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_prior"] = atr_prior
    out["close_pos"] = close_pos
    return out


def generate_signals(df, n_atr, k_atr, lower_frac, hold_max):
    ind = indicators(df, n_atr, k_atr, lower_frac, hold_max)
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Barra de expansión: rango verdadero > k_atr * ATR previo, con cierre
    # en el tercio (o fracción) inferior de su propio rango.
    expansion = (ind["true_range"] > k_atr * ind["atr_prior"]) & (
        ind["close_pos"] <= lower_frac
    )
    expansion = expansion.fillna(False)

    # Barra siguiente ya cerrada que NO marca mínimo inferior al de la
    # barra de expansión (estabilización).
    confirm = (low >= low.shift(1)).fillna(False)

    # La entrada, evaluada en la barra i, solo usa información de i-2 y
    # i-1 (ambas ya cerradas): expansión dos barras atrás + confirmación
    # una barra atrás.
    entry_cond = expansion.shift(2, fill_value=False) & confirm.shift(
        1, fill_value=False
    )

    # Referencias (máximo/mínimo) de la barra de expansión, alineadas con
    # la barra de entrada.
    exp_high = high.shift(2)
    exp_low = low.shift(2)

    n = len(df)
    close_vals = close.values
    entry_cond_vals = entry_cond.values
    exp_high_vals = exp_high.values
    exp_low_vals = exp_low.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    ref_high = np.nan
    ref_low = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_vals[i]
            exit_now = False
            if not np.isnan(ref_high) and c > ref_high:
                exit_now = True
            elif not np.isnan(ref_low) and c < ref_low:
                exit_now = True
            elif bars_in_trade >= hold_max:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                ref_high = np.nan
                ref_low = np.nan
        else:
            if entry_cond_vals[i]:
                eh = exp_high_vals[i]
                el = exp_low_vals[i]
                if not (np.isnan(eh) or np.isnan(el)):
                    entries_arr[i] = True
                    in_position = True
                    bars_in_trade = 0
                    ref_high = eh
                    ref_low = el

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits