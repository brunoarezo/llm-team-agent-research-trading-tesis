import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "entry_hour": (0, 23, "int"),
    "hold_bars": (3, 40, "int"),
}


def _weekly_prior_return(df):
    # Para cada barra, calcula el retorno de la "semana previa completa":
    # close del último viernes frente al close del viernes anterior a ese.
    # Solo usa información ya cerrada y conocida antes de la barra actual.
    idx = df.index
    dow = idx.dayofweek
    close = df["close"]

    # Serie de closes de viernes, indexada por fecha (NaN en días no-viernes).
    friday_close = close.where(dow == 4)
    # Propaga hacia adelante el último close de viernes conocido en o antes
    # de cada barra (no usa datos futuros: ffill solo mira hacia atrás).
    last_friday_close = friday_close.ffill()

    # El viernes anterior a ese: tomamos la serie de "último viernes conocido"
    # y la desplazamos de forma causal buscando el cambio de valor previo,
    # es decir el valor de last_friday_close justo antes de que cambiara
    # por última vez. Para esto, nos quedamos solo con los valores en las
    # barras de viernes (ya cerradas) y hacemos ffill con shift(1) sobre esa
    # subserie para obtener el viernes anterior al último.
    friday_only = friday_close.dropna()
    prev_friday_of_friday = friday_only.shift(1)
    # Reindexamos esa serie "viernes anterior al último viernes" sobre todo
    # el índice y propagamos hacia adelante (causal).
    prev_friday_close = prev_friday_of_friday.reindex(idx).ffill()

    weekly_ret = (last_friday_close - prev_friday_close) / prev_friday_close
    return weekly_ret


def indicators(df, entry_dow, entry_hour, hold_bars):
    weekly_ret = _weekly_prior_return(df)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_entry_slot = (dow == entry_dow) & (hour == entry_hour)

    # Mínimo de las dos barras previas (continuo, causal).
    prior_low_min = df["low"].shift(1).rolling(window=2, min_periods=2).min()

    out = pd.DataFrame(index=df.index)
    out["weekly_prior_return"] = weekly_ret
    out["is_entry_slot"] = is_entry_slot.astype(float)
    out["prior_two_bar_low_min"] = prior_low_min
    return out


def generate_signals(df, entry_dow, entry_hour, hold_bars):
    ind = indicators(df, entry_dow, entry_hour, hold_bars)

    weekly_ret = ind["weekly_prior_return"]
    is_entry_slot = ind["is_entry_slot"] > 0.5
    prior_low_min = ind["prior_two_bar_low_min"]

    weekly_bearish = weekly_ret < 0

    entries = is_entry_slot & weekly_bearish & weekly_ret.notna()
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"]

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        stop_level = prior_low_min.iloc[pos]
        target_pos = min(pos + hold_bars, n - 1)

        exit_pos = target_pos
        if not np.isnan(stop_level):
            start_check = pos + 1
            end_check = min(pos + hold_bars, n - 1)
            if start_check <= end_check:
                window_close = close.iloc[start_check:end_check + 1]
                breach = window_close < stop_level
                if breach.any():
                    first_breach_idx = breach.idxmax()
                    first_breach_pos = df.index.get_loc(first_breach_idx)
                    exit_pos = min(exit_pos, first_breach_pos)

        exits.iloc[exit_pos] = True

    return entries, exits