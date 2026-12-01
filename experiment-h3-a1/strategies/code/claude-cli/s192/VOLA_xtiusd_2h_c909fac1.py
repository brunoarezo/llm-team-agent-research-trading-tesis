import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ratio_n": (10, 60, "int"),
    "pct": (0.5, 0.95, "float"),
    "hold_bars": (1, 20, "int"),
    "target_buffer": (0.0, 0.02, "float"),
}


def indicators(df, ratio_n, pct, hold_bars, target_buffer):
    """
    Expone los valores continuos que sustentan la señal:
      - ret: retorno de la barra (close/open - 1)
      - ratio: volumen / |retorno| (fricción: mucha actividad para poco desplazamiento)
      - ratio_threshold: percentil `pct` de `ratio` sobre las últimas `ratio_n`
        barras cerradas (ventana móvil terminada en la barra actual, sin mirar
        al futuro)
      - rolling_max_abs_ret: máximo de |retorno| sobre esa misma ventana, usado
        para excluir la barra si ES el reprecio más grande de la ventana
      - raw_entry_signal: condición cruda de entrada (retorno negativo,
        fricción anormalmente alta, y no es el mayor |retorno| de la ventana)
      - target_level / stop_level: niveles de salida derivados de la propia
        barra (máximo * (1+target_buffer) y mínimo), disponibles en cada barra
        por si se usara esa barra como señal
    """
    eps = 1e-9

    ret = df["close"] / df["open"] - 1.0
    abs_ret = ret.abs()
    ratio = df["volume"] / (abs_ret + eps)

    # Ventana móvil que termina en la barra actual (incluida): usa solo datos
    # ya cerrados hasta el instante de decisión, sin lookahead.
    ratio_threshold = ratio.rolling(window=ratio_n, min_periods=ratio_n).quantile(pct)
    rolling_max_abs_ret = abs_ret.rolling(window=ratio_n, min_periods=ratio_n).max()

    raw_entry_signal = (
        (ret < 0)
        & (ratio >= ratio_threshold)
        & (abs_ret < rolling_max_abs_ret)
    ).fillna(False)

    target_level = df["high"] * (1.0 + target_buffer)
    stop_level = df["low"]

    out = pd.DataFrame(
        {
            "ret": ret,
            "ratio": ratio,
            "ratio_threshold": ratio_threshold,
            "rolling_max_abs_ret": rolling_max_abs_ret,
            "raw_entry_signal": raw_entry_signal.astype(bool),
            "target_level": target_level,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ratio_n, pct, hold_bars, target_buffer):
    ind = indicators(df, ratio_n, pct, hold_bars, target_buffer)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    raw_entry = ind["raw_entry_signal"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()

    in_position = False
    target_price = np.nan
    stop_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = highs[i] >= target_price
            hit_stop = lows[i] <= stop_price
            time_exit = bars_held >= hold_bars
            if hit_target or hit_stop or time_exit:
                exits_arr[i] = True
                in_position = False
                target_price = np.nan
                stop_price = np.nan
                bars_held = 0
                # no se reabre en la misma barra en la que se cerró
                continue

        if (not in_position) and raw_entry[i]:
            entries_arr[i] = True
            in_position = True
            target_price = highs[i] * (1.0 + target_buffer)
            stop_price = lows[i]
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits