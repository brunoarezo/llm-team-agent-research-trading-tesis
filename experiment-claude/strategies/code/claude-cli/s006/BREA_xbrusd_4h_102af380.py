import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_period": (20, 60, "int"),       # canal de ruptura (Donchian alto), centrado en 40 barras de 4h
    "exit_period": (10, 35, "int"),        # canal de salida corto, centrado en 20 barras
    "atr_period": (20, 60, "int"),         # ventana del ATR usado para filtro de expansión y para el stop
    "range_expansion_mult": (1.0, 2.0, "float"),  # umbral de expansión del rango real vs ATR, centrado en 1.3
    "stop_atr_mult": (1.0, 4.0, "float"),  # múltiplo de ATR para el stop inicial, centrado en 2.0
}


def indicators(df, entry_period, exit_period, atr_period, range_expansion_mult, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    # Rango verdadero (True Range) de la barra actual: usa solo datos hasta el cierre de la barra actual.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR "en curso" (incluye la barra actual) y su versión desplazada un periodo, que es la que se usa
    # para comparar contra la barra de ruptura, evitando que la propia barra de ruptura infle su propio ATR.
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_prev = atr.shift(1)

    # Canal de entrada: máximo de las `entry_period` barras PREVIAS, excluyendo la barra actual.
    donchian_high_entry = high.rolling(entry_period, min_periods=entry_period).max().shift(1)

    # Canal de salida: mínimo de las `exit_period` barras PREVIAS, excluyendo la barra actual.
    donchian_low_exit = low.rolling(exit_period, min_periods=exit_period).min().shift(1)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "atr_prev": atr_prev,
            "donchian_high_entry": donchian_high_entry,
            "donchian_low_exit": donchian_low_exit,
            "range_expansion_ratio": tr / atr_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_period, exit_period, atr_period, range_expansion_mult, stop_atr_mult):
    ind = indicators(df, entry_period, exit_period, atr_period, range_expansion_mult, stop_atr_mult)

    close = df["close"]
    open_ = df["open"]

    # Condición de ruptura evaluada AL CIERRE de cada barra:
    #   - cierre supera el máximo de las `entry_period` barras previas
    #   - rango verdadero de esa barra > range_expansion_mult * ATR (calculado sin incluir la propia barra)
    breakout_raw = (close > ind["donchian_high_entry"]) & (
        ind["true_range"] > range_expansion_mult * ind["atr_prev"]
    )
    breakout_raw = breakout_raw.fillna(False)

    # La entrada se ejecuta en la APERTURA de la barra siguiente al cierre que confirmó la ruptura.
    entry_signal = breakout_raw.shift(1).fillna(False)

    # Señal de canal de salida (evaluada al cierre, usando el mínimo de las `exit_period` barras previas).
    exit_channel_signal = (close < ind["donchian_low_exit"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_sig_vals = entry_signal.to_numpy()
    exit_chan_vals = exit_channel_signal.to_numpy()
    atr_prev_vals = ind["atr_prev"].to_numpy()
    open_vals = open_.to_numpy(dtype="float64")
    close_vals = close.to_numpy(dtype="float64")

    entries_arr = entries.to_numpy().copy()
    exits_arr = exits.to_numpy().copy()

    in_position = False
    stop_price = np.nan

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i] and not np.isnan(atr_prev_vals[i]) and not np.isnan(open_vals[i]):
                entry_price = open_vals[i]
                # Stop inicial fijo, calculado con el ATR conocido en el momento de la decisión de ruptura
                # (barra anterior al cierre que disparó la señal), sin usar información futura.
                stop_price = entry_price - stop_atr_mult * atr_prev_vals[i]
                entries_arr[i] = True
                in_position = True
        else:
            hit_channel = bool(exit_chan_vals[i])
            hit_stop = (not np.isnan(close_vals[i])) and (close_vals[i] < stop_price)
            if hit_channel or hit_stop:
                exits_arr[i] = True
                in_position = False
                stop_price = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits