import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_period": (100, 300, "int"),
    "eff_period": (50, 150, "int"),
    "eff_entry": (0.15, 0.45, "float"),
    "eff_exit": (0.05, 0.25, "float"),
    "atr_mult": (1.0, 4.0, "float"),
}


def indicators(df, ma_period, eff_period, eff_entry, eff_exit, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media movil de tendencia
    sma = close.rolling(ma_period, min_periods=ma_period).mean()

    # Ratio de eficiencia de Kaufman sobre eff_period barras
    net_change = (close - close.shift(eff_period)).abs()
    path_sum = close.diff().abs().rolling(eff_period, min_periods=eff_period).sum()
    efficiency = net_change / path_sum
    efficiency = efficiency.replace([np.inf, -np.inf], np.nan)

    # Posicion dentro del rango de las ultimas 48 barras
    range_window = 48
    roll_high = high.rolling(range_window, min_periods=range_window).max()
    roll_low = low.rolling(range_window, min_periods=range_window).min()
    range_span = roll_high - roll_low
    pos_in_range = (close - roll_low) / range_span
    pos_in_range = pos_in_range.replace([np.inf, -np.inf], np.nan)

    # ATR sobre 48 barras para el stop por recorrido adverso
    atr_window = 48
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    out = pd.DataFrame(
        {
            "sma": sma,
            "efficiency": efficiency,
            "pos_in_range": pos_in_range,
            "roll_high": roll_high,
            "roll_low": roll_low,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_period, eff_period, eff_entry, eff_exit, atr_mult):
    close = df["close"]
    ind = indicators(df, ma_period, eff_period, eff_entry, eff_exit, atr_mult)

    sma = ind["sma"]
    efficiency = ind["efficiency"]
    pos_in_range = ind["pos_in_range"]
    atr = ind["atr"]

    upper_third = 2.0 / 3.0

    raw_condition = (
        (close > sma)
        & (efficiency > eff_entry)
        & (pos_in_range > upper_third)
    ).fillna(False)

    # La entrada se ejecuta en la apertura de la barra siguiente a la
    # que cumplio todas las condiciones (solo usa informacion pasada).
    signal_bar = raw_condition.shift(1).fillna(False).to_numpy()

    close_arr = close.to_numpy()
    sma_arr = sma.to_numpy()
    efficiency_arr = efficiency.to_numpy()
    atr_arr = atr.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    peak = -np.inf

    for i in range(n):
        if not in_position:
            if signal_bar[i]:
                entries[i] = True
                in_position = True
                peak = close_arr[i]
        else:
            if close_arr[i] > peak:
                peak = close_arr[i]

            below_sma = np.isnan(sma_arr[i]) or close_arr[i] < sma_arr[i]
            low_efficiency = np.isnan(efficiency_arr[i]) or efficiency_arr[i] < eff_exit
            stop_hit = (
                not np.isnan(atr_arr[i])
                and close_arr[i] < peak - atr_mult * atr_arr[i]
            )

            if below_sma or low_efficiency or stop_hit:
                exits[i] = True
                in_position = False
                peak = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits