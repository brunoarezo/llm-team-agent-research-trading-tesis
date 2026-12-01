import pandas as pd
import numpy as np

PARAM_SPACE = {
    "asia_end_hour": (3, 13, "int"),
    "mult_atr": (0.3, 2.0, "float"),
    "hold_bars": (2, 16, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "atr_period": (7, 25, "int"),
}


def indicators(df, asia_end_hour, mult_atr, hold_bars, stop_atr, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # ATR(atr_period) causal (usa solo cierres pasados vía shift(1))
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=int(atr_period), min_periods=int(atr_period)).mean()

    hour = df.index.hour
    # Última hora que pertenece a la ventana asiática y primera hora tras su cierre
    last_hour = int(asia_end_hour - 1) % 24
    entry_hour = int(asia_end_hour) % 24

    is_session_close = pd.Series(hour == last_hour, index=df.index)
    is_entry_hour = pd.Series(hour == entry_hour, index=df.index)

    # Precio de cierre de la última barra de cada ventana asiática (NaN el resto del tiempo)
    session_close_price = close.where(is_session_close)

    # Cierre de la ventana asiática PREVIA, disponible de forma causal:
    # ffill() sólo propaga hacia adelante valores ya conocidos, y el shift(1)
    # adicional excluye el propio valor de la barra actual (si la hubiera).
    prev_session_close_price = session_close_price.ffill().shift(1)

    # Desplazamiento (en precio, mismas unidades que el ATR) acumulado entre
    # el cierre de la ventana asiática previa y el de la actual, medido SOLO
    # en las barras de cierre de ventana.
    A_at_close = session_close_price - prev_session_close_price

    # Valor de A y de ATR "congelados" al cierre de la ventana, disponibles en
    # la barra siguiente (primera barra tras hora_fin_asia) vía shift(1):
    # ambas son la barra inmediatamente anterior a la barra de entrada.
    A_signal = A_at_close.shift(1)
    atr_signal = atr.shift(1)
    threshold = -float(mult_atr) * atr_signal

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_session_close"] = is_session_close.astype(float)
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["session_close_price"] = session_close_price
    out["A_at_close"] = A_at_close
    out["A_signal"] = A_signal
    out["atr_signal"] = atr_signal
    out["threshold"] = threshold
    return out


def generate_signals(df, asia_end_hour, mult_atr, hold_bars, stop_atr, atr_period):
    ind = indicators(df, asia_end_hour, mult_atr, hold_bars, stop_atr, atr_period)

    close = df["close"]
    low = df["low"]
    n = len(df)

    raw_entry = (
        (ind["is_entry_hour"] > 0)
        & ind["A_signal"].notna()
        & ind["threshold"].notna()
        & (ind["A_signal"] < ind["threshold"])
    )

    close_vals = close.values
    low_vals = low.values
    atr_signal_vals = ind["atr_signal"].values
    raw_entry_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    stop_price = 0.0
    bars_in_trade = 0
    hold_bars_i = int(hold_bars)
    stop_atr_f = float(stop_atr)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_stop = low_vals[i] <= stop_price
            hit_time = bars_in_trade >= hold_bars_i
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and raw_entry_vals[i] and not exits_arr[i]:
            atr_i = atr_signal_vals[i]
            entry_price = close_vals[i]
            if not np.isnan(atr_i) and atr_i > 0 and not np.isnan(entry_price):
                entries_arr[i] = True
                in_position = True
                stop_price = entry_price - stop_atr_f * atr_i
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits