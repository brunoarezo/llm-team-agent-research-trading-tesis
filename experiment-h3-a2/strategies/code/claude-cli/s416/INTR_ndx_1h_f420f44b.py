import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (16, 21, "int"),
    "umbral_dia": (0.001, 0.012, "float"),
    "media_larga": (150, 900, "int"),
    "hold_bars": (1, 4, "int"),
}


def _session_day_return(df):
    # Retorno acumulado del día desde la primera barra cerrada de la sesión
    # hasta la barra ANTERIOR (sin usar la barra en curso).
    day = df.index.normalize()
    first_open = df.groupby(day)["open"].transform("first")
    prev_close = df["close"].shift(1)
    same_day_prev = day == pd.Series(day, index=df.index).shift(1)
    day_ret = (prev_close / first_open) - 1.0
    day_ret = day_ret.where(same_day_prev)
    return day_ret


def indicators(df, hora_entrada, umbral_dia, media_larga, hold_bars):
    close = df["close"]
    day = df.index.normalize()

    day_return_prev = _session_day_return(df)

    sma_larga = close.rolling(window=media_larga, min_periods=media_larga).mean()
    sma_prev = sma_larga.shift(1)
    close_prev = close.shift(1)

    hour_of_bar = df.index.hour

    # última barra de la sesión por día (para marcar salidas de fin de sesión)
    last_bar_of_day = (day != pd.Series(day, index=df.index).shift(-1).infer_objects(copy=False)) if False else None
    is_last_bar = day.to_series(index=df.index) if False else None

    out = pd.DataFrame(index=df.index)
    out["day_return_prev"] = day_return_prev
    out["sma_larga"] = sma_larga
    out["close_prev"] = close_prev
    out["sma_prev"] = sma_prev
    out["hour_of_bar"] = hour_of_bar
    return out


def generate_signals(df, hora_entrada, umbral_dia, media_larga, hold_bars):
    close = df["close"]
    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)

    day_return_prev = _session_day_return(df)
    sma_larga = close.rolling(window=media_larga, min_periods=media_larga).mean()
    sma_prev = sma_larga.shift(1)
    close_prev = close.shift(1)

    hour_of_bar = df.index.hour

    day_negativo = day_return_prev <= -umbral_dia
    tendencia_ok = close_prev > sma_prev
    hora_ok = hour_of_bar == hora_entrada

    entries = hora_ok & day_negativo & tendencia_ok
    entries = entries.fillna(False)

    # Índice de barra dentro de cada día (0-based), usado para saber cuántas
    # barras quedan hasta el fin de sesión.
    bar_idx_in_day = df.groupby(day_series).cumcount()
    bars_per_day = df.groupby(day_series)["close"].transform("size")
    bars_remaining = bars_per_day - bar_idx_in_day - 1  # barras tras la actual, misma sesión

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    pos_array = np.arange(n)
    bars_remaining_arr = bars_remaining.to_numpy()

    for pos in entry_positions:
        remaining = bars_remaining_arr[pos]
        offset = int(min(hold_bars, remaining)) if remaining > 0 else 0
        if offset <= 0:
            # no quedan barras en la sesión tras la entrada: salir en la
            # siguiente barra disponible (la última de la sesión ya fue la
            # de entrada, no hay barra futura que marcar distinta a sí misma)
            exit_pos = pos
        else:
            exit_pos = pos + offset
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits