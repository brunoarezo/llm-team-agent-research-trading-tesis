import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.3, 2.5, "float"),
    "hora_entrada": (14, 20, "int"),
    "ventana_rango": (10, 40, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}

_DIAS_ACTIVOS = (0, 1, 2, 3, 4)  # lunes a viernes


def _session_returns_and_range(df, hora_entrada):
    idx = df.index
    dates = idx.normalize()
    hours = idx.hour

    open_col = df["open"]
    close_col = df["close"]
    high_col = df["high"]
    low_col = df["low"]

    day_group = pd.Series(dates, index=idx)

    # apertura de la sesion de cada barra (primer open del dia, ya conocido
    # al momento de esa barra porque es <= barra actual)
    session_open = open_col.groupby(day_group).transform("first")

    # retorno acumulado desde la apertura hasta el cierre de CADA barra
    cum_ret = (close_col - session_open) / session_open

    # retorno acumulado hasta el cierre de la barra ANTERIOR (sin usar la
    # barra actual): shift(1) dentro del mismo dia
    prev_cum_ret = cum_ret.groupby(day_group).shift(1)

    # rango de sesion hasta la barra anterior (high acumulado - low acumulado
    # de barras ya cerradas, calculado con expanding y luego shift)
    running_high = high_col.groupby(day_group).cummax()
    running_low = low_col.groupby(day_group).cummin()
    running_range = (running_high - running_low) / session_open
    prev_running_range = running_range.groupby(day_group).shift(1)

    return prev_cum_ret, prev_running_range, dates, hours, session_open


def indicators(df, umbral_ret, hora_entrada, ventana_rango, stop_atr):
    prev_cum_ret, prev_running_range, dates, hours, session_open = _session_returns_and_range(
        df, hora_entrada
    )

    # rango tipico de sesion: para cada dia, el rango final de sesion
    # (max high - min low del dia completo), tomado de dias YA CERRADOS
    # anteriores mediante shift a nivel diario
    daily_high = df["high"].groupby(dates).max()
    daily_low = df["low"].groupby(dates).min()
    daily_open = df["open"].groupby(dates).first()
    daily_range = (daily_high - daily_low) / daily_open

    # promedio movil de rangos de dias pasados (shift(1) para no incluir el
    # dia en curso), reindexado a nivel de barra
    avg_range_daily = daily_range.shift(1).rolling(ventana_rango, min_periods=5).mean()
    avg_range_per_bar = dates.map(avg_range_daily)
    avg_range_per_bar = pd.Series(avg_range_per_bar.values, index=df.index)

    # retorno normalizado por el rango tipico historico (desviaciones)
    norm_ret = prev_cum_ret / avg_range_per_bar.replace(0, np.nan)

    # ATR(14) de 1h, con barras ya cerradas (shift(1) para no usar la barra actual)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=5).mean().shift(1)

    out = pd.DataFrame(index=df.index)
    out["prev_cum_ret"] = prev_cum_ret
    out["prev_running_range"] = prev_running_range
    out["avg_range_hist"] = avg_range_per_bar
    out["norm_ret"] = norm_ret
    out["atr14"] = atr14
    out["hour"] = hours
    out["dow"] = pd.Series(dates.dayofweek, index=df.index)
    return out


def generate_signals(df, umbral_ret, hora_entrada, ventana_rango, stop_atr):
    ind = indicators(df, umbral_ret, hora_entrada, ventana_rango, stop_atr)

    dates = df.index.normalize()
    hours = df.index.hour

    # ultima barra de cada dia (para la salida y para detectar si la
    # barra de entrada coincide con la ultima)
    is_last_bar_of_day = hours == hours.to_series().groupby(dates).transform("max").values

    entry_condition = (
        (hours == hora_entrada)
        & (ind["norm_ret"] < -umbral_ret)
        & (ind["dow"].isin(_DIAS_ACTIVOS))
    )
    entry_condition = entry_condition.fillna(False)

    entries = pd.Series(False, index=df.index)
    entries[entry_condition] = True

    # salida en la ultima barra de la sesion, para todos los dias en los
    # que hubo una entrada ese mismo dia
    entry_dates = set(dates[entries].unique())
    exit_condition = pd.Series(
        [d in entry_dates and last for d, last in zip(dates, is_last_bar_of_day)],
        index=df.index,
    )

    # stop de proteccion opcional: si el precio cae mas de stop_atr*ATR14
    # desde el precio de entrada, salir en esa misma barra
    entry_price = pd.Series(np.nan, index=df.index)
    entry_price[entries] = df.loc[entries, "close"]
    entry_price_by_day = entry_price.groupby(dates).transform(
        lambda s: s.ffill()
    )
    entry_atr = ind["atr14"].copy()
    entry_atr_val = pd.Series(np.nan, index=df.index)
    entry_atr_val[entries] = ind.loc[entries, "atr14"]
    entry_atr_by_day = entry_atr_val.groupby(dates).transform(lambda s: s.ffill())

    has_open_position = entry_price_by_day.notna()
    stop_level = entry_price_by_day - stop_atr * entry_atr_by_day
    stop_hit = has_open_position & (df["close"] < stop_level)

    exits = (exit_condition | stop_hit).fillna(False)
    exits = exits & has_open_position.fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits