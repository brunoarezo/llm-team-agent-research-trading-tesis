import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_tics": (10, 120, "int"),
    "umbral_tics": (0.3, 1.0, "float"),
    "min_desplazamiento": (0.1, 1.5, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, ventana_tics, umbral_tics, min_desplazamiento, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    med_tics = volume.rolling(ventana_tics, min_periods=ventana_tics).median()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ventana_tics, min_periods=ventana_tics).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    bar_return = close - open_

    is_low_liquidity = volume < (umbral_tics * med_tics)
    is_lower_third = close_pos_in_range <= (1.0 / 3.0)
    is_down_shock = (-bar_return) > (min_desplazamiento * atr)

    out = pd.DataFrame(index=df.index)
    out["med_tics"] = med_tics
    out["atr"] = atr
    out["close_pos_in_range"] = close_pos_in_range
    out["bar_return"] = bar_return
    out["is_low_liquidity"] = is_low_liquidity.astype(float)
    out["is_lower_third"] = is_lower_third.astype(float)
    out["is_down_shock"] = is_down_shock.astype(float)
    return out


def generate_signals(df, ventana_tics, umbral_tics, min_desplazamiento, hold_bars):
    ind = indicators(df, ventana_tics, umbral_tics, min_desplazamiento, hold_bars)

    signal_bar = (
        (ind["is_low_liquidity"] > 0.5)
        & (ind["is_lower_third"] > 0.5)
        & (ind["is_down_shock"] > 0.5)
    ).fillna(False)

    # La entrada se ejecuta en la apertura de la barra siguiente a la señal.
    entries = signal_bar.shift(1).fillna(False).astype(bool)

    high = df["high"].to_numpy()
    close = df["close"].to_numpy()
    entries_arr = entries.to_numpy()
    n = len(df)

    exits_arr = np.zeros(n, dtype=bool)

    bars_in_trade = 0
    signal_high = np.nan
    in_position = False

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            recovered = (not np.isnan(signal_high)) and (close[i] > signal_high)
            timed_out = bars_in_trade >= hold_bars
            if recovered or timed_out:
                exits_arr[i] = True
                in_position = False
                signal_high = np.nan
                bars_in_trade = 0

        if entries_arr[i] and not in_position:
            in_position = True
            bars_in_trade = 0
            # La barra de señal es la barra anterior a la entrada.
            if i - 1 >= 0:
                signal_high = high[i - 1]
            else:
                signal_high = np.nan

    entries_final = pd.Series(entries_arr, index=df.index).astype(bool)
    exits_final = pd.Series(exits_arr, index=df.index).astype(bool)

    return entries_final, exits_final