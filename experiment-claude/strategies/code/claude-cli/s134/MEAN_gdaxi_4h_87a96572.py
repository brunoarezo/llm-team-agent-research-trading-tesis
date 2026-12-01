import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.0, 3.0, "float"),
    "close_pos": (0.05, 0.5, "float"),
    "ma_len": (50, 300, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, atr_n, exp_mult, close_pos, ma_len, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    range_ratio = bar_range / atr.replace(0, np.nan)

    close_position = (close - low) / bar_range.replace(0, np.nan)

    bar_return = close - open_

    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "close_position": close_position,
            "bar_return": bar_return,
            "sma": sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, exp_mult, close_pos, ma_len, hold_bars):
    ind = indicators(df, atr_n, exp_mult, close_pos, ma_len, hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Barra de pánico (barra "t-1" del enunciado): rango expandido, cierre en
    # el cuartil bajo, retorno negativo. Solo usa datos de su propia barra.
    is_panic = (
        (ind["bar_range"] > exp_mult * ind["atr"])
        & (ind["close_position"] < close_pos)
        & (ind["bar_return"] < 0)
    )

    # Barra de confirmación (barra "t"): no hace nuevo mínimo y cierra por
    # encima del cierre previo. Usa datos hasta la barra actual, ninguno futuro.
    low_prev = low.shift(1)
    close_prev = close.shift(1)
    is_confirm = (low >= low_prev) & (close > close_prev) & is_panic.shift(1).fillna(False)

    # Filtro de régimen alcista de largo plazo.
    regime_ok = close > ind["sma"]

    signal = (is_confirm & regime_ok).fillna(False)

    # high/low de la barra de pánico (una barra antes de la de confirmación),
    # necesarios como referencia de objetivo/stop mientras dura la posición.
    panic_high = high.shift(1)
    panic_low = low.shift(1)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    signal_v = signal.to_numpy()
    panic_high_v = panic_high.to_numpy()
    panic_low_v = panic_low.to_numpy()
    close_v = close.to_numpy()

    in_position = False
    ref_high = np.nan
    ref_low = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_v[i] > ref_high:
                exits[i] = True
                in_position = False
            elif close_v[i] < ref_low:
                exits[i] = True
                in_position = False
            elif bars_held >= hold_bars:
                exits[i] = True
                in_position = False
        else:
            if i > 0 and signal_v[i - 1] and not np.isnan(panic_high_v[i - 1]) and not np.isnan(panic_low_v[i - 1]):
                entries[i] = True
                in_position = True
                ref_high = panic_high_v[i - 1]
                ref_low = panic_low_v[i - 1]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits