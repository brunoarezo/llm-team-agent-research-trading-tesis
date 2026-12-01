import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_comp": (8, 30, "int"),
    "q_comp": (0.2, 0.65, "float"),
    "hold": (3, 16, "int"),
}


def indicators(df, w_comp, q_comp, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Ventana comprimida: w_comp barras ya cerradas ANTERIORES a t.
    # shift(1) excluye la barra actual; rolling(w_comp) sobre eso cubre
    # exactamente las w_comp barras previas a t.
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    range_high = prev_high.rolling(window=w_comp, min_periods=w_comp).max()
    range_low = prev_low.rolling(window=w_comp, min_periods=w_comp).min()
    comp_range = range_high - range_low

    # Cuantil q_comp de la distribucion de R sobre las ultimas 250 barras
    # cerradas (ventana de referencia fija, no es parametro libre).
    ref_window = 250
    rolling_quantile = comp_range.shift(1).rolling(
        window=ref_window, min_periods=ref_window
    ).quantile(q_comp)

    is_compressed = comp_range <= rolling_quantile

    breakout_level = range_high
    stop_level = range_low

    out = pd.DataFrame(index=df.index)
    out["comp_range"] = comp_range
    out["rolling_quantile"] = rolling_quantile
    out["is_compressed"] = is_compressed.astype(float)
    out["breakout_level"] = breakout_level
    out["stop_level"] = stop_level
    out["close"] = close
    return out


def generate_signals(df, w_comp, q_comp, hold):
    ind = indicators(df, w_comp, q_comp, hold)

    close = df["close"]
    is_compressed = ind["is_compressed"] == 1.0
    breakout_level = ind["breakout_level"]
    stop_level = ind["stop_level"]

    valid = breakout_level.notna() & stop_level.notna() & ind["rolling_quantile"].notna()

    # Barra no operable: las 00:00 del broker.
    hour = pd.Series(df.index.hour, index=df.index)
    is_midnight = hour == 0

    breakout_raw = is_compressed & (close > breakout_level) & valid

    # Si la ruptura ocurre en la barra de las 00:00, se difiere la entrada
    # al cierre de la barra de 04:00 siempre que en ella siga cumpliendose
    # la condicion de ruptura (close > nivel de las MISMAS w_comp barras
    # que originaron la senal en 00:00, es decir el nivel vigente en esa
    # barra de 00:00, ya que la estructura de referencia no cambia por
    # esperar una barra).
    deferred_level = breakout_level.where(is_midnight & breakout_raw).ffill(limit=1)
    deferred_stop = stop_level.where(is_midnight & breakout_raw).ffill(limit=1)
    came_from_midnight_defer = is_midnight.shift(1).fillna(False) & breakout_raw.shift(1).fillna(False)

    deferred_entry = (
        came_from_midnight_defer
        & (~is_midnight)
        & (close > deferred_level)
        & deferred_level.notna()
    )

    # Entrada directa: ruptura en barra no-00:00.
    direct_entry = breakout_raw & (~is_midnight)

    raw_entry_signal = direct_entry | deferred_entry

    # El nivel de stop estructural asociado a cada entrada (para la salida
    # por falsacion). Usamos el nivel vigente en el momento de la entrada:
    # si es directa, stop_level de esa barra; si es diferida, el stop
    # congelado desde la barra de 00:00.
    entry_stop_level = stop_level.where(direct_entry)
    entry_stop_level = entry_stop_level.combine_first(deferred_stop.where(deferred_entry))

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    current_stop = np.nan

    idx = df.index
    entry_sig_arr = raw_entry_signal.to_numpy()
    close_arr = close.to_numpy()
    stop_arr = entry_stop_level.to_numpy()
    midnight_arr = is_midnight.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_sig_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                current_stop = stop_arr[i]
        else:
            bars_in_trade += 1
            hit_stop = (not np.isnan(current_stop)) and (close_arr[i] < current_stop)
            hit_hold = bars_in_trade >= hold

            should_exit = hit_stop or hit_hold

            if should_exit:
                if midnight_arr[i]:
                    # Diferir cierre a la barra de 04:00: no se marca salida
                    # aqui, se mantiene la posicion un paso mas y se fuerza
                    # la salida en la siguiente barra no-00:00.
                    continue
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                current_stop = np.nan

    return entries, exits