import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sd": (10, 40, "int"),
    "k_sd": (0.3, 2.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def _weekly_friday_return(df):
    idx = df.index
    dow = idx.dayofweek  # 0=lunes, 4=viernes

    is_friday = dow == 4
    # última barra de cada viernes (la siguiente barra no es viernes o cambia de día)
    next_is_friday = np.roll(is_friday, -1)
    next_is_friday[-1] = False
    last_friday_bar = is_friday & (~next_is_friday)

    friday_close = pd.Series(np.where(last_friday_bar, df["close"].values, np.nan), index=idx)
    friday_close = friday_close.ffill()

    # retorno semanal = cambio entre cierre de viernes actual y cierre de viernes anterior
    # usamos el valor de friday_close ya conocido en cada barra (solo pasado)
    prev_friday_close = friday_close.shift(1)
    # cuando friday_close cambia de valor respecto al anterior, ese es el nuevo cierre
    weekly_ret = (friday_close - prev_friday_close) / prev_friday_close

    return friday_close, last_friday_bar, weekly_ret


def _monday_first_bar(df):
    idx = df.index
    dow = idx.dayofweek
    is_monday = dow == 0
    prev_is_monday = np.roll(is_monday, 1)
    prev_is_monday[0] = False
    first_monday_bar = is_monday & (~prev_is_monday)
    return first_monday_bar


def indicators(df, n_sd, k_sd, hold_bars):
    friday_close, last_friday_bar, weekly_ret = _weekly_friday_return(df)

    # serie de retornos semanales solo en las barras de cierre de viernes (evita repetir el mismo valor)
    weekly_ret_at_friday = weekly_ret.where(last_friday_bar)
    weekly_ret_ffill = weekly_ret_at_friday.ffill()

    # desviación típica de las últimas n_sd observaciones semanales (solo pasado, shift(1) para no incluir la actual)
    weekly_ret_series_only = weekly_ret_at_friday.dropna()
    rolling_sd_at_friday = weekly_ret_series_only.rolling(n_sd, min_periods=max(3, n_sd // 2)).std()
    rolling_sd_full = rolling_sd_at_friday.reindex(df.index).ffill()

    # el sd usado para decidir el lunes debe basarse en semanas previas (excluir la semana que se acaba de cerrar)
    rolling_sd_prev = rolling_sd_full.shift(1).ffill()

    threshold = k_sd * rolling_sd_prev

    out = pd.DataFrame(index=df.index)
    out["weekly_return"] = weekly_ret_ffill
    out["rolling_std"] = rolling_sd_prev
    out["threshold"] = threshold
    out["last_friday_bar"] = last_friday_bar
    out["first_monday_bar"] = _monday_first_bar(df)
    return out


def generate_signals(df, n_sd, k_sd, hold_bars):
    ind = indicators(df, n_sd, k_sd, hold_bars)

    weekly_return = ind["weekly_return"]
    threshold = ind["threshold"]
    first_monday_bar = ind["first_monday_bar"].fillna(False).astype(bool)

    condition = (weekly_return < 0) & (weekly_return.abs() > threshold) & threshold.notna()

    entries = (first_monday_bar & condition).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    dow = df.index.dayofweek

    entry_positions = np.flatnonzero(entries.values)
    for pos in entry_positions:
        exit_pos = min(pos + hold_bars, n - 1)

        # buscar el índice de la última barra del martes de esa misma semana (si existe hacia adelante)
        limit = min(pos + 10, n - 1)  # ventana de búsqueda razonable (unos días)
        tuesday_positions = [p for p in range(pos, limit + 1) if dow[p] == 1]
        if tuesday_positions:
            last_tuesday_pos = max(tuesday_positions)
            # última barra del martes: siguiente barra ya no es martes (o es fin de datos)
            if last_tuesday_pos + 1 >= n or dow[last_tuesday_pos + 1] != 1:
                forced_exit_pos = last_tuesday_pos
            else:
                forced_exit_pos = last_tuesday_pos
            exit_pos = min(exit_pos, forced_exit_pos)

        exit_pos = min(exit_pos, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits