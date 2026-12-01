import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 50, "int"),
    "k_sd": (0.5, 3.0, "float"),
    "n_seq": (2, 6, "int"),
    "atr_mult": (1.0, 3.0, "float"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, n_ma, k_sd, n_seq, atr_mult, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    # Media móvil y dispersión de retornos, solo con datos hasta la barra actual.
    sma = close.rolling(window=n_ma, min_periods=n_ma).mean()
    returns = close.pct_change()
    ret_std = returns.rolling(window=n_ma, min_periods=n_ma).std()

    # Banda inferior: SMA reducida en k_sd desviaciones típicas de los retornos.
    lower_band = sma * (1.0 - k_sd * ret_std)

    # Rango verdadero (True Range) y su media de las últimas 20 barras.
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr20 = true_range.rolling(window=20, min_periods=20).mean()

    # Conteo de barras bajistas consecutivas dentro de la ventana n_seq.
    bearish = (close < open_).astype(float)
    bearish_count = bearish.rolling(window=n_seq, min_periods=n_seq).sum()

    out = pd.DataFrame(
        {
            "sma": sma,
            "ret_std": ret_std,
            "lower_band": lower_band,
            "true_range": true_range,
            "atr20": atr20,
            "bearish_count": bearish_count,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ma, k_sd, n_seq, atr_mult, hold_bars):
    ind = indicators(df, n_ma, k_sd, n_seq, atr_mult, hold_bars)
    close = df["close"]

    # Condiciones de entrada: precio bajo la banda, secuencia bajista completa
    # y expansión del rango verdadero (capitulación, no deriva ordenada).
    cond_band = close < ind["lower_band"]
    cond_seq = ind["bearish_count"] >= n_seq
    cond_range = ind["true_range"] > (atr_mult * ind["atr20"])

    raw_entries = (cond_band & cond_seq & cond_range).fillna(False).to_numpy()
    sma_vals = ind["sma"].to_numpy()
    close_vals = close.to_numpy()

    n = len(df)
    final_entries = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            sma_i = sma_vals[i]
            exit_by_ma = (not np.isnan(sma_i)) and (close_vals[i] > sma_i)
            exit_by_time = bars_held >= hold_bars
            if exit_by_ma or exit_by_time:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and raw_entries[i]:
            final_entries[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(final_entries, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits