import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_seq": (2, 6, "int"),
    "k_atr": (0.3, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_seq, k_atr, n_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True Range y ATR causales (solo usan datos hasta la barra t)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    # Longitud de la racha de cierres consecutivos a la baja terminando en t
    down = close < prev_close
    reset_group = (~down).cumsum()
    run_len = down.groupby(reset_group).cumcount() + 1
    run_len = run_len.where(down, 0).astype(float)

    # Caída acumulada sobre la ventana de n_seq barras
    seq_return = close / close.shift(n_seq) - 1.0

    # Umbral de caída en función del ATR normalizado por el precio
    atr_threshold = -k_atr * atr / close

    # Volumen máximo de las últimas n_atr barras (incluye la barra actual)
    vol_rolling_max = volume.rolling(n_atr, min_periods=n_atr).max()

    # Máximo de la secuencia de entrada (nivel de salida por reversión)
    seq_high = high.rolling(n_seq, min_periods=n_seq).max()

    out = pd.DataFrame(
        {
            "atr": atr,
            "run_len": run_len,
            "seq_return": seq_return,
            "atr_threshold": atr_threshold,
            "volume": volume,
            "vol_rolling_max": vol_rolling_max,
            "seq_high": seq_high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_seq, k_atr, n_atr, hold_bars):
    ind = indicators(df, n_seq, k_atr, n_atr, hold_bars)

    close_v = df["close"].values
    run_len = ind["run_len"].values
    seq_return = ind["seq_return"].values
    atr_threshold = ind["atr_threshold"].values
    vol = ind["volume"].values
    vol_max = ind["vol_rolling_max"].values
    seq_high = ind["seq_high"].values

    n = len(df)

    # Señal de rechazo de rango: se evalúa con datos ya cerrados de la barra t
    signal = np.zeros(n, dtype=bool)
    for t in range(n):
        if (
            np.isnan(atr_threshold[t])
            or np.isnan(seq_return[t])
            or np.isnan(vol_max[t])
            or np.isnan(seq_high[t])
        ):
            continue
        if run_len[t] < n_seq:
            continue
        if not (seq_return[t] < atr_threshold[t]):
            continue
        if vol[t] >= vol_max[t]:
            # barra de máximo volumen de la ventana -> probable noticia, se excluye
            continue
        signal[t] = True

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    target_level = np.nan

    for t in range(n):
        if in_position:
            bars_held = t - entry_bar
            if close_v[t] > target_level or bars_held >= hold_bars:
                exits[t] = True
                in_position = False
            continue

        # entrada en la apertura de la barra siguiente a la señal
        if t > 0 and signal[t - 1]:
            entries[t] = True
            in_position = True
            entry_bar = t
            target_level = seq_high[t - 1]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits