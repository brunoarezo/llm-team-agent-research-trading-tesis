import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sigma": (10, 60, "int"),
    "mult_sigma": (1.5, 4.0, "float"),
    "n_confirm": (2, 10, "int"),
    "hold_bars": (4, 40, "int"),
}


def indicators(df, n_sigma, mult_sigma, n_confirm, hold_bars):
    close = df["close"]
    ret = close.pct_change()

    # desviación típica de los retornos de las n_sigma barras previas,
    # excluyendo el propio retorno actual (shift(1) antes de rolling)
    rolling_std = ret.shift(1).rolling(window=n_sigma, min_periods=n_sigma).std()

    drop_in_sigmas = ret / rolling_std

    # mínimo de las n_confirm barras previas (sin incluir la actual)
    rolling_min_prev = close.shift(1).rolling(window=n_confirm, min_periods=n_confirm).min()

    is_new_low = close <= rolling_min_prev

    close_prev = close.shift(1)

    out = pd.DataFrame(
        {
            "ret": ret,
            "rolling_std": rolling_std,
            "drop_in_sigmas": drop_in_sigmas,
            "rolling_min_prev": rolling_min_prev,
            "is_new_low": is_new_low.astype(float),
            "close_prev": close_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_sigma, mult_sigma, n_confirm, hold_bars):
    ind = indicators(df, n_sigma, mult_sigma, n_confirm, hold_bars)
    close = df["close"]

    vertical_drop = ind["drop_in_sigmas"] < -mult_sigma
    not_new_low = ~(ind["is_new_low"].astype(bool))

    signal_bar = vertical_drop & not_new_low

    # desplazamiento de una barra: la señal de la barra t se opera en t+1
    entries_raw = signal_bar.shift(1).fillna(False)

    # nivel de referencia para la salida: close_prev de la barra de señal,
    # también desplazado una barra para alinear con la entrada
    target_level = ind["close_prev"].shift(1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    exit_target = np.nan

    entries_raw_vals = entries_raw.values
    target_level_vals = target_level.values
    close_vals = close.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i] and not np.isnan(target_level_vals[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
                exit_target = target_level_vals[i]
        else:
            bars_in_position += 1
            recovered = close_vals[i] >= exit_target
            timed_out = bars_in_position >= hold_bars
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
                exit_target = np.nan

    return entries, exits