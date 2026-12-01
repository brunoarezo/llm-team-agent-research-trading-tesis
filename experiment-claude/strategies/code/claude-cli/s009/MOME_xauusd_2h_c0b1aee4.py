import pandas as pd
import numpy as np

PARAM_SPACE = {
    "periodo_rango": (10, 30, "int"),
    "umbral_expansion": (1.1, 2.2, "float"),
    "posicion_cierre": (0.5, 0.9, "float"),
    "periodo_momentum": (10, 30, "int"),
    "barras_salida": (3, 12, "int"),
}


def indicators(df, periodo_rango, umbral_expansion, posicion_cierre, periodo_momentum, barras_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango verdadero (True Range)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Media del rango verdadero de las periodo_rango barras previas (sin incluir la actual)
    avg_true_range = true_range.shift(1).rolling(window=periodo_rango, min_periods=periodo_rango).mean()

    # Ratio de expansion de rango
    range_expansion_ratio = true_range / avg_true_range

    # Posicion del cierre dentro del rango de la barra actual [0,1]
    bar_range = high - low
    close_position_in_bar = (close - low) / bar_range.replace(0, np.nan)

    # Momentum: cierre actual vs cierre de periodo_momentum barras atras
    close_n_ago = close.shift(periodo_momentum)
    momentum = close - close_n_ago

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["avg_true_range"] = avg_true_range
    out["range_expansion_ratio"] = range_expansion_ratio
    out["close_position_in_bar"] = close_position_in_bar
    out["momentum"] = momentum
    return out


def generate_signals(df, periodo_rango, umbral_expansion, posicion_cierre, periodo_momentum, barras_salida):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, periodo_rango, umbral_expansion, posicion_cierre, periodo_momentum, barras_salida)

    expansion_ok = ind["range_expansion_ratio"] > umbral_expansion
    close_pos_ok = ind["close_position_in_bar"] > posicion_cierre
    momentum_ok = ind["momentum"] > 0

    entries = expansion_ok & close_pos_ok & momentum_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        entry_low = low_arr[i]
        time_exit_pos = i + barras_salida
        stop_exit_pos = None

        end_scan = min(time_exit_pos, n - 1)
        for j in range(i + 1, end_scan + 1):
            if close_arr[j] < entry_low:
                stop_exit_pos = j
                break

        if stop_exit_pos is not None:
            exits.iloc[stop_exit_pos] = True
        elif time_exit_pos < n:
            exits.iloc[time_exit_pos] = True
        # si ninguna de las dos condiciones cabe dentro del dataframe, no se marca salida
        # (se cerrara implicitamente al final del backtest)

    return entries, exits