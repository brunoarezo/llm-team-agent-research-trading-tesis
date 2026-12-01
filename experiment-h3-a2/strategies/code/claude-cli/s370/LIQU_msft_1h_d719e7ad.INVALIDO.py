import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pos_max": (0.1, 0.5, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "vol_window": (10, 50, "int"),
    "hold_bars": (1, 2, "int"),
    "tp_atr": (0.5, 3.0, "float"),
}


def indicators(df, close_pos_max, vol_mult, vol_window, hold_bars, tp_atr):
    eps = 1e-9

    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    # Posicion del cierre dentro del rango de la propia barra (0 = extremo bajo, 1 = extremo alto)
    rng = high - low
    close_pos = (close - low) / (rng + eps)

    # Actividad de tics (proxy: volumen) frente a su media movil causal
    vol_ma = volume.rolling(window=vol_window, min_periods=vol_window).mean()
    vol_ratio = volume / (vol_ma + eps)

    # Retorno de la propia barra (open->close)
    bar_return = (close - open_) / (open_ + eps)

    # ATR(14) clasico, solo con informacion pasada/presente de la barra
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    # Marca de "ultima barra de la sesion regular": hora de inicio de la ultima
    # barra horaria completa de la sesion (15:00-16:00 ET), regla fija conocida
    # de antemano, no derivada de datos futuros.
    hour = df.index.hour
    last_bar_of_day = pd.Series((hour == 15).astype(int), index=df.index)

    # Nivel de take-profit continuo (referencia, no la senal en si)
    tp_level = close + tp_atr * atr

    out = pd.DataFrame(
        {
            "close_pos": close_pos,
            "vol_ratio": vol_ratio,
            "bar_return": bar_return,
            "atr": atr,
            "last_bar_of_day": last_bar_of_day,
            "tp_level": tp_level,
        },
        index=df.index,
    )

    # hold_bars no genera una columna propia (es un entero de conteo de barras
    # usado solo en la logica de salida), pero se declara explicitamente para
    # cumplir el contrato de parametros compartidos.
    _ = hold_bars

    return out


def generate_signals(df, close_pos_max, vol_mult, vol_window, hold_bars, tp_atr):
    ind = indicators(df, close_pos_max, vol_mult, vol_window, hold_bars, tp_atr)

    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_pos = ind["close_pos"]
    vol_ratio = ind["vol_ratio"]
    bar_return = ind["bar_return"]
    atr = ind["atr"]
    last_bar_of_day = ind["last_bar_of_day"]

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_since_entry = 0

    close_vals = close.values
    close_pos_vals = close_pos.values
    vol_ratio_vals = vol_ratio.values
    bar_return_vals = bar_return.values
    atr_vals = atr.values
    last_bar_vals = last_bar_of_day.values

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            price_now = close_vals[i]
            tp_hit = (not np.isnan(entry_atr)) and (
                (price_now - entry_price) >= tp_atr * entry_atr
            )
            forced = bars_since_entry >= hold_bars
            if tp_hit or forced:
                exits.iat[i] = True
                in_position = False

        if not in_position:
            if (
                last_bar_vals[i] == 1
                and not np.isnan(close_pos_vals[i])
                and not np.isnan(vol_ratio_vals[i])
                and not np.isnan(bar_return_vals[i])
                and not np.isnan(atr_vals[i])
                and close_pos_vals[i] < close_pos_max
                and vol_ratio_vals[i] > vol_mult
                and bar_return_vals[i] < 0
            ):
                entries.iat[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_since_entry = 0

    return entries, exits