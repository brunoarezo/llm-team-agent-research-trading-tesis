import numpy as np
import pandas as pd

PARAM_SPACE = {
    "mult_exp": (1.0, 3.0, "float"),
    "frac_vol": (0.3, 0.9, "float"),
    "n_ref": (10, 50, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, mult_exp, frac_vol, n_ref, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # Rango verdadero de cada barra
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Mediana de referencia del rango verdadero: n_ref barras previas a la barra actual
    ref_median_tr = true_range.rolling(n_ref).median().shift(1)

    # Media de referencia de volumen: n_ref barras previas a la barra actual
    ref_mean_vol = volume.rolling(n_ref).mean().shift(1)

    tr_ratio = true_range / ref_median_tr
    vol_ratio = volume / ref_mean_vol
    bearish_bar = (close < open_).astype(float)
    close_change = close - close.shift(1)

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "ref_median_tr": ref_median_tr,
            "ref_mean_vol": ref_mean_vol,
            "tr_ratio": tr_ratio,
            "vol_ratio": vol_ratio,
            "bearish_bar": bearish_bar,
            "close_change": close_change,
        },
        index=df.index,
    )
    return out


def generate_signals(df, mult_exp, frac_vol, n_ref, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    ind = indicators(df, mult_exp, frac_vol, n_ref, hold_bars)
    true_range = ind["true_range"]
    ref_median_tr = ind["ref_median_tr"]
    ref_mean_vol = ind["ref_mean_vol"]

    # Condición (a): barra t-1 bajista con expansión de rango verdadero
    tr_prev = true_range.shift(1)
    ref_median_tr_prev = ref_median_tr.shift(1)
    bearish_prev = close.shift(1) < open_.shift(1)
    expansion_prev = tr_prev >= (mult_exp * ref_median_tr_prev)
    cond_a = bearish_prev & expansion_prev

    # Condición (b): volumen de la barra t muy por debajo de la media de referencia
    cond_b = volume < (frac_vol * ref_mean_vol)

    # Condición (c): primer signo de absorción, cierre por encima del cierre previo
    cond_c = close > close.shift(1)

    raw_entries = (cond_a & cond_b & cond_c).fillna(False).to_numpy()

    # Niveles de la barra de expansión bajista (t-1), disponibles en la barra t
    exp_high = high.shift(1).to_numpy()
    exp_low = low.shift(1).to_numpy()
    close_arr = close.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    cur_exp_high = np.nan
    cur_exp_low = np.nan

    for i in range(n):
        if not in_position:
            if raw_entries[i] and not np.isnan(exp_high[i]) and not np.isnan(exp_low[i]):
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                cur_exp_high = exp_high[i]
                cur_exp_low = exp_low[i]
        else:
            bars_in_trade += 1
            price = close_arr[i]
            exit_now = False
            if bars_in_trade >= hold_bars:
                exit_now = True
            elif price >= cur_exp_high:
                exit_now = True
            elif price < cur_exp_low:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                cur_exp_high = np.nan
                cur_exp_low = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s