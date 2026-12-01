import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bars": (2, 6, "int"),          # barras usadas para el retorno acumulado de caida
    "vol_window": (100, 300, "int"),  # ventana de barras cerradas para std y mediana de volumen
    "entry_z": (0.8, 2.5, "float"),   # multiplo de la std de retornos de n_bars para disparar entrada
    "volume_mult": (1.0, 2.5, "float"),  # multiplo de la mediana de volumen exigido en la barra de entrada
    "exit_z": (0.5, 2.0, "float"),    # multiplo de std para el take-profit; el stop usa 2x este valor
}


def _compute(df, n_bars, vol_window, entry_z, volume_mult, exit_z):
    close = df["close"]
    volume = df["volume"]
    idx = df.index

    # Retorno acumulado de las ultimas n_bars barras (solo informacion pasada)
    ret_n = close / close.shift(n_bars) - 1.0

    # Volatilidad historica de ese retorno sobre vol_window barras cerradas previas
    std_ret_n = ret_n.rolling(vol_window, min_periods=vol_window).std()

    # Mediana de volumen de tics sobre la misma ventana historica
    median_vol = volume.rolling(vol_window, min_periods=vol_window).median()
    volume_ratio = volume / median_vol

    # Hora de cierre de cada barra, fijada de antemano (no depende de datos futuros)
    minutes_of_day = pd.Series(idx.hour * 60 + idx.minute, index=idx)
    session_close_min = 16 * 60           # cierre de la sesion de contado (16:00)
    last_two_hours_start = session_close_min - 120  # 14:00

    in_last_two_hours = (minutes_of_day > last_two_hours_start) & (minutes_of_day <= session_close_min)
    is_session_end = (minutes_of_day == session_close_min)

    # Condicion de entrada: caida acelerada acompanada de volumen forzado, solo en el tramo horario
    drop_condition = ret_n < (-entry_z * std_ret_n)
    volume_condition = volume > (volume_mult * median_vol)
    raw_entries = (in_last_two_hours & drop_condition & volume_condition).fillna(False)

    # Agrupacion causal por operacion: el contador solo crece con entradas ya observadas
    entry_group = raw_entries.cumsum()

    # Precio y volatilidad de referencia fijados en la propia barra de entrada (causal)
    entry_price = close.groupby(entry_group).transform("first")
    std_at_entry = std_ret_n.groupby(entry_group).transform("first")

    ret_since_entry = close / entry_price - 1.0

    # Conteo causal de cierres de sesion vistos desde la entrada (incluye la propia barra)
    session_end_count_since_entry = is_session_end.astype(int).groupby(entry_group).cumsum()

    return {
        "ret_n": ret_n,
        "std_ret_n": std_ret_n,
        "median_vol": median_vol,
        "volume_ratio": volume_ratio,
        "in_last_two_hours": in_last_two_hours,
        "is_session_end": is_session_end,
        "raw_entries": raw_entries,
        "entry_group": entry_group,
        "ret_since_entry": ret_since_entry,
        "std_at_entry": std_at_entry,
        "session_end_count_since_entry": session_end_count_since_entry,
    }


def indicators(df, n_bars, vol_window, entry_z, volume_mult, exit_z):
    c = _compute(df, n_bars, vol_window, entry_z, volume_mult, exit_z)
    return pd.DataFrame(
        {
            "ret_n": c["ret_n"],
            "std_ret_n": c["std_ret_n"],
            "median_vol": c["median_vol"],
            "volume_ratio": c["volume_ratio"],
            "in_last_two_hours": c["in_last_two_hours"].astype(float),
            "is_session_end": c["is_session_end"].astype(float),
            "ret_since_entry": c["ret_since_entry"],
            "std_at_entry": c["std_at_entry"],
            "session_end_count_since_entry": c["session_end_count_since_entry"].astype(float),
        },
        index=df.index,
    )


def generate_signals(df, n_bars, vol_window, entry_z, volume_mult, exit_z):
    c = _compute(df, n_bars, vol_window, entry_z, volume_mult, exit_z)

    entries = c["raw_entries"].fillna(False)

    valid_group = c["entry_group"] > 0

    take_profit = c["ret_since_entry"] > (exit_z * c["std_at_entry"])
    stop_loss = c["ret_since_entry"] < (-2.0 * exit_z * c["std_at_entry"])
    time_exit = c["is_session_end"] & (c["session_end_count_since_entry"] >= 2)

    exits = (take_profit | stop_loss | time_exit) & valid_group
    exits = exits.fillna(False)

    return entries, exits