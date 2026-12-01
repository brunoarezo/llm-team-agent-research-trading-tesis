import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_exp": (1.2, 3.5, "float"),
    "k_cuerpo": (0.15, 0.6, "float"),
    "k_vol": (0.6, 1.8, "float"),
    "hold_bars": (2, 24, "int"),
}


def indicators(df, n_atr, k_exp, k_cuerpo, k_vol, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # Rango verdadero de cada barra (usa solo el cierre de la barra anterior,
    # no hay adelanto de información)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Media del rango verdadero y mediana del volumen de las n_atr barras
    # PREVIAS a la actual (shift(1) tras el rolling asegura que la barra t
    # no se compara consigo misma)
    avg_true_range = true_range.rolling(window=n_atr, min_periods=n_atr).mean().shift(1)
    volume_median = volume.rolling(window=n_atr, min_periods=n_atr).median().shift(1)

    body = (close - open_).abs()

    range_expansion = true_range / avg_true_range.replace(0, np.nan)
    body_ratio = body / true_range.replace(0, np.nan)
    volume_ratio = volume / volume_median.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "avg_true_range": avg_true_range,
            "range_expansion": range_expansion,
            "body": body,
            "body_ratio": body_ratio,
            "volume_median": volume_median,
            "volume_ratio": volume_ratio,
        },
        index=df.index,
    )

    return out


def generate_signals(df, n_atr, k_exp, k_cuerpo, k_vol, hold_bars):
    ind = indicators(df, n_atr, k_exp, k_cuerpo, k_vol, hold_bars)

    # (a) expansion de rango, (b) cuerpo pequeño dentro del rango,
    # (c) volumen de tics confirmando actividad real
    signal = (
        (ind["range_expansion"] > k_exp)
        & (ind["body_ratio"] < k_cuerpo)
        & (ind["volume_ratio"] > k_vol)
    ).fillna(False)

    n = len(df)
    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()

    entries = signal.copy()
    exits = pd.Series(False, index=df.index)

    signal_positions = np.flatnonzero(signal.to_numpy())

    for i in signal_positions:
        entry_pos = i + 1  # entrada en la apertura de la barra siguiente
        if entry_pos >= n:
            # no queda barra siguiente en la que materializar la entrada
            entries.iloc[i] = False
            continue

        signal_low = low_arr[i]
        limit = min(entry_pos + hold_bars, n)

        exit_pos = None
        for j in range(entry_pos, limit):
            if close_arr[j] < signal_low:
                exit_pos = j  # invalidacion: el barrido no era limpio
                break

        if exit_pos is None:
            exit_pos = limit - 1  # salida por tiempo (hold_bars barras)

        exits.iloc[exit_pos] = True

    return entries, exits