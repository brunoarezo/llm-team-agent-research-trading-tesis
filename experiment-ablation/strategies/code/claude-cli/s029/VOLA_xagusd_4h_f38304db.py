import pandas as pd
import numpy as np

PARAM_SPACE = {
    "expansion_mult": (1.2, 5.0, "float"),
    "atr_lookback": (5, 30, "int"),
    "close_pos_threshold": (0.1, 0.5, "float"),
    "exit_ma": (5, 50, "int"),
    "max_hold": (3, 30, "int"),
}


def indicators(df, expansion_mult, atr_lookback, close_pos_threshold, exit_ma, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    prev_close = close.shift(1)

    # Rango verdadero de la barra (usa solo el cierre previo, dato ya conocido)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Media del rango verdadero de las últimas atr_lookback barras, excluyendo
    # la barra actual (shift(1)) para que la propia expansión no infle su
    # referencia y para no usar información contemporánea/futura.
    atr_avg = true_range.shift(1).rolling(window=int(atr_lookback), min_periods=int(atr_lookback)).mean()

    expansion_ratio = true_range / atr_avg

    # Posición del cierre dentro del rango de su propia barra (dato contemporáneo,
    # no futuro: solo usa high/low/close de la barra actual)
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    # Retorno intrabarra (apertura -> cierre de la misma barra)
    bar_return = close / open_ - 1.0

    # Media móvil causal para la salida (incluye la barra actual, no futuras)
    exit_ma_value = close.rolling(window=int(exit_ma), min_periods=int(exit_ma)).mean()

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr_avg": atr_avg,
            "expansion_ratio": expansion_ratio,
            "close_pos": close_pos,
            "bar_return": bar_return,
            "exit_ma_value": exit_ma_value,
        },
        index=df.index,
    )
    return out


def generate_signals(df, expansion_mult, atr_lookback, close_pos_threshold, exit_ma, max_hold):
    ind = indicators(df, expansion_mult, atr_lookback, close_pos_threshold, exit_ma, max_hold)

    raw_entry = (
        (ind["expansion_ratio"] > expansion_mult)
        & (ind["close_pos"] < close_pos_threshold)
        & (ind["bar_return"] < 0)
    ).fillna(False)

    close = df["close"]
    high = df["high"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_vals = raw_entry.values
    close_vals = close.values
    high_vals = high.values
    ma_vals = ind["exit_ma_value"].values

    in_position = False
    entry_high = np.nan
    bars_held = 0
    max_hold_int = int(max_hold)

    for i in range(n):
        if in_position:
            bars_held += 1
            recovered_ma = (not np.isnan(ma_vals[i])) and (close_vals[i] > ma_vals[i])
            broke_entry_high = close_vals[i] > entry_high
            timed_out = bars_held >= max_hold_int
            if recovered_ma or broke_entry_high or timed_out:
                exits.iat[i] = True
                in_position = False
                entry_high = np.nan
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_high = high_vals[i]
                bars_held = 0

    return entries, exits