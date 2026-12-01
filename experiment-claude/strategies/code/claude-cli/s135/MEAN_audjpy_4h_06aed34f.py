import pandas as pd
import numpy as np

PARAM_SPACE = {
    "impulso_barras": (3, 12, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "recuperacion_frac": (0.2, 0.8, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, impulso_barras, k_atr, atr_n, recuperacion_frac, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # ATR de referencia: el valor ya calculado en la barra previa al inicio
    # del impulso (dato pasado respecto a la barra actual, sin fuga futura).
    atr_ref = atr.shift(impulso_barras)

    close_start = close.shift(impulso_barras)
    ret_impulso = close / close_start - 1.0
    price_drop = close_start - close
    threshold = k_atr * atr_ref

    range_high = high.rolling(impulso_barras).max()
    range_low = low.rolling(impulso_barras).min()
    span = range_high - range_low
    range_pos = (close - range_low) / span.replace(0.0, np.nan)

    # Máximo previo al inicio del impulso (barra inmediatamente anterior a
    # la ventana del impulso).
    pre_impulso_high = high.shift(impulso_barras)

    entry_signal = (price_drop > threshold) & (range_pos <= (1.0 / 3.0))
    entry_signal = entry_signal.fillna(False)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_ref": atr_ref,
            "ret_impulso": ret_impulso,
            "price_drop": price_drop,
            "threshold": threshold,
            "range_high": range_high,
            "range_low": range_low,
            "range_pos": range_pos,
            "pre_impulso_high": pre_impulso_high,
            "entry_signal": entry_signal.astype(int),
        },
        index=df.index,
    )
    return out


def generate_signals(df, impulso_barras, k_atr, atr_n, recuperacion_frac, hold_max):
    ind = indicators(df, impulso_barras, k_atr, atr_n, recuperacion_frac, hold_max)

    entry_signal = ind["entry_signal"].astype(bool).to_numpy()
    pre_impulso_high = ind["pre_impulso_high"].to_numpy()
    close_vals = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    target_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = (not np.isnan(target_level)) and (close_vals[i] >= target_level)
            timed_out = bars_held >= hold_max
            if hit_target or timed_out:
                exits[i] = True
                in_position = False
                bars_held = 0
                target_level = np.nan
        else:
            if entry_signal[i]:
                ph = pre_impulso_high[i]
                c = close_vals[i]
                if not np.isnan(ph):
                    entries[i] = True
                    in_position = True
                    bars_held = 0
                    target_level = c + recuperacion_frac * (ph - c)

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits