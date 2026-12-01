import pandas as pd
import numpy as np

PARAM_SPACE = {
    "open_bars": (1, 6, "int"),
    "ret_threshold": (0.0, 0.004, "float"),
    "entry_offset_bars": (1, 6, "int"),
}


def indicators(df, open_bars, ret_threshold, entry_offset_bars):
    idx = df.index

    # Identificador de día (entero creciente, basado solo en el índice).
    day_vals = pd.factorize(idx.normalize())[0]
    day_id = pd.Series(day_vals, index=idx, name="day_id")

    # Posición de la barra dentro del día, contada SOLO desde el inicio del
    # día hasta la barra actual (cumcount es siempre hacia adelante, nunca
    # usa barras futuras del mismo día).
    bars_since_open = df["close"].groupby(day_id).cumcount()

    # Open del día: siempre corresponde a una barra ya ocurrida (la primera
    # del día), nunca a una barra futura.
    day_open = df["open"].groupby(day_id).transform("first")
    open_ret_raw = df["close"] / day_open - 1.0

    # Rendimiento del tramo de apertura: se calcula únicamente en la barra
    # `open_bars`-ésima del día y se propaga hacia adelante DENTRO del mismo
    # día (ffill por grupo), nunca hacia atrás ni entre días.
    is_open_bar = bars_since_open == (open_bars - 1)
    open_ret_masked = open_ret_raw.where(is_open_bar)
    open_ret_signal = open_ret_masked.groupby(day_id).ffill()

    # Longitud de sesión estimada: se usa la longitud del día ANTERIOR
    # (ya completado y conocido en su totalidad) como estimador de la
    # longitud de la sesión actual. Nunca se usa el tamaño del día en curso,
    # que incluiría barras futuras de ese mismo día.
    day_lengths = df["close"].groupby(day_id).size()
    day_lengths_prev = day_lengths.shift(1)  # desplazamiento hacia atrás (seguro)
    last_pos_in_day_est = day_id.map(day_lengths_prev) - 1
    entry_pos_target = last_pos_in_day_est - entry_offset_bars

    out = pd.DataFrame(index=idx)
    out["day_id"] = day_vals
    out["bars_since_open"] = bars_since_open.astype(float)
    out["open_ret_signal"] = open_ret_signal
    out["last_pos_in_day_est"] = last_pos_in_day_est
    out["entry_pos_target"] = entry_pos_target
    return out


def generate_signals(df, open_bars, ret_threshold, entry_offset_bars):
    ind = indicators(df, open_bars, ret_threshold, entry_offset_bars)

    bars_since_open = ind["bars_since_open"]
    open_ret_signal = ind["open_ret_signal"]
    entry_pos_target = ind["entry_pos_target"]
    last_pos_in_day_est = ind["last_pos_in_day_est"]

    valid_entry_target = (
        entry_pos_target.notna()
        & (entry_pos_target >= (open_bars - 1))
        & (entry_pos_target >= 0)
    )
    is_entry_bar = valid_entry_target & (bars_since_open == entry_pos_target)
    signal_positive = open_ret_signal.notna() & (open_ret_signal > ret_threshold)
    entries = (is_entry_bar & signal_positive).fillna(False).astype(bool)

    valid_exit_target = last_pos_in_day_est.notna() & (last_pos_in_day_est >= 0)
    is_exit_bar = valid_exit_target & (bars_since_open >= last_pos_in_day_est)
    exits = is_exit_bar.fillna(False).astype(bool)

    return entries, exits