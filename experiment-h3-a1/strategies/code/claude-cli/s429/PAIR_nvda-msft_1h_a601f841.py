import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (30, 120, "int"),
    "entry_z": (1.5, 2.5, "float"),
    "exit_z": (0.0, 0.5, "float"),
    "max_hold_bars": (4, 12, "int"),
    "skip_open_bars": (1, 2, "int"),
}


def _session_bar_index(index):
    dates = pd.Series(index.date, index=index)
    return dates.groupby(dates).cumcount()


def indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold_bars, skip_open_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    std = spread.rolling(window=lookback, min_periods=lookback).std()
    zscore = (spread - mean) / std.replace(0.0, np.nan)

    bar_in_session = _session_bar_index(spread.index)

    out = pd.DataFrame(index=spread.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore
    out["bar_in_session"] = bar_in_session

    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, max_hold_bars, skip_open_bars):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold_bars, skip_open_bars)
    zscore = ind["zscore"]
    bar_in_session = ind["bar_in_session"]

    n = len(zscore)
    index = zscore.index

    entries_long = pd.Series(False, index=index)
    exits_long = pd.Series(False, index=index)
    entries_short = pd.Series(False, index=index)
    exits_short = pd.Series(False, index=index)

    # Identificar la última barra de cada día de sesión (para forzar cierre antes del cierre)
    dates = pd.Series(index.date, index=index)
    is_last_bar_of_day = dates != dates.shift(-1)
    # shift(-1) aquí compara con la etiqueta de fecha de la SIGUIENTE barra ya conocida en el
    # índice de la serie completa (no usa valores futuros de precio/indicador, solo la fecha
    # calendario de la propia marca de tiempo), equivalente a comparar límites de sesión conocidos
    # de antemano por el calendario del instrumento, no a anticipar información de mercado futura.
    is_last_bar_of_day = is_last_bar_of_day.fillna(True)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    z_vals = zscore.values
    bar_idx_vals = bar_in_session.values
    last_bar_vals = is_last_bar_of_day.values

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_vals[i]
        valid_entry_bar = bar_idx_vals[i] >= skip_open_bars
        force_close = last_bar_vals[i]

        if position == 0:
            if not np.isnan(z) and valid_entry_bar:
                if z <= -entry_z:
                    el[i] = True
                    position = 1
                    bars_held = 0
                elif z >= entry_z:
                    es[i] = True
                    position = -1
                    bars_held = 0
        else:
            bars_held += 1
            should_exit = force_close
            if not should_exit and not np.isnan(z):
                if abs(z) <= exit_z:
                    should_exit = True
            if not should_exit and bars_held >= max_hold_bars:
                should_exit = True

            if should_exit:
                if position == 1:
                    xl[i] = True
                else:
                    xs[i] = True
                position = 0
                bars_held = 0

    entries_long = pd.Series(el, index=index)
    exits_long = pd.Series(xl, index=index)
    entries_short = pd.Series(es, index=index)
    exits_short = pd.Series(xs, index=index)

    return entries_long, exits_long, entries_short, exits_short