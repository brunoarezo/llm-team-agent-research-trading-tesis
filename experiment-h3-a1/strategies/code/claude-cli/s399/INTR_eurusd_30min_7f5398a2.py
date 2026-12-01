import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 6, "int"),
    "umbral_us": (0.0005, 0.006, "float"),
    "ma_corto": (5, 40, "int"),
    "hold_bars": (2, 16, "int"),
    "hora_corte_us": (18, 23, "int"),
}


def _us_session_return(df, hora_corte_us, hora_inicio_us=13):
    # Devuelve, por cada fecha calendario, el retorno de la sesión americana
    # de ese día: close de la última barra antes de hora_corte_us sobre
    # close de la barra de hora_inicio_us del mismo día.
    dates = df.index.date
    hours = df.index.hour

    close_open_mask = hours == hora_inicio_us
    close_end_mask = hours < hora_corte_us

    open_close = pd.Series(np.where(close_open_mask, df["close"].values, np.nan), index=df.index)
    open_close = open_close.groupby(dates).transform(lambda s: s.ffill().bfill())
    # usamos solo el primer valor disponible del día para el open de referencia
    open_ref = pd.Series(np.where(close_open_mask, df["close"].values, np.nan), index=df.index)
    open_ref = open_ref.groupby(dates).transform("first")

    end_close = pd.Series(np.where(close_end_mask, df["close"].values, np.nan), index=df.index)
    end_close_last = end_close.groupby(dates).transform(lambda s: s.ffill().iloc[-1] if s.notna().any() else np.nan)
    # el ultimo close antes del corte, por dia
    end_close_per_day = end_close.groupby(dates).transform(lambda s: s.ffill())

    us_ret = (end_close_per_day - open_ref) / open_ref
    return us_ret


def _session_return_by_day(df, hora_corte_us, hora_inicio_us=13):
    # Retorno de sesión americana calculado por día calendario (un valor por día),
    # luego mapeado de vuelta y desplazado 1 día calendario para evitar look-ahead.
    dates = pd.Series(df.index.date, index=df.index)
    hours = df.index.hour

    open_mask = hours == hora_inicio_us
    cutoff_mask = hours < hora_corte_us

    tmp = pd.DataFrame({
        "date": dates.values,
        "close": df["close"].values,
        "open_mask": open_mask,
        "cutoff_mask": cutoff_mask,
    }, index=df.index)

    daily_open = tmp[tmp["open_mask"]].groupby("date")["close"].first()
    daily_last_before_cutoff = tmp[tmp["cutoff_mask"]].groupby("date")["close"].last()

    daily_ret = (daily_last_before_cutoff - daily_open) / daily_open
    daily_ret = daily_ret.sort_index()

    unique_dates = sorted(set(dates.values))
    # para cada dia, el retorno disponible es el de UN dia calendario anterior
    date_to_prev_ret = {}
    ret_values = daily_ret.values
    ret_dates = list(daily_ret.index)
    for i, d in enumerate(unique_dates):
        # buscamos el ultimo dia con sesion registrada estrictamente anterior a d
        prev_val = np.nan
        for j in range(len(ret_dates) - 1, -1, -1):
            if ret_dates[j] < d:
                prev_val = ret_values[j]
                break
        date_to_prev_ret[d] = prev_val

    mapped = dates.map(date_to_prev_ret)
    mapped.index = df.index
    return mapped


def indicators(df, hora_entrada, umbral_us, ma_corto, hold_bars, hora_corte_us):
    close = df["close"]

    prev_us_ret = _session_return_by_day(df, hora_corte_us=hora_corte_us, hora_inicio_us=13)

    ma = close.rolling(window=ma_corto, min_periods=ma_corto).mean()

    tr = pd.concat([
        (df["high"] - df["low"]),
        (df["high"] - close.shift(1)).abs(),
        (df["low"] - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame({
        "prev_us_session_return": prev_us_ret,
        "ma_corto": ma,
        "atr20": atr20,
        "hour": hour,
        "close": close,
    }, index=df.index)
    return out


def generate_signals(df, hora_entrada, umbral_us, ma_corto, hold_bars, hora_corte_us):
    ind = indicators(df, hora_entrada, umbral_us, ma_corto, hold_bars, hora_corte_us)
    close = df["close"]
    hour = ind["hour"]

    in_window = (hour >= hora_entrada) & (hour < hora_entrada + 1)
    weak_us_close = ind["prev_us_session_return"] < -umbral_us
    below_ma = close < ind["ma_corto"]

    entries = (in_window & weak_us_close & below_ma).fillna(False)

    # salida por tiempo: hold_bars barras despues de la entrada
    exit_time = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.values)
    n = len(df)
    for pos in entry_positions:
        target = pos + hold_bars
        if target < n:
            exit_time.iloc[target] = True

    # salida por reversion a la media: close supera ma_corto + k*atr20
    k = 0.5
    revert = close > (ind["ma_corto"] + k * ind["atr20"])
    revert = revert.fillna(False)

    # salida forzada en la hora de apertura de Londres (mas tardia disponible, 8h)
    london_open_hour = 8
    forced_exit = (hour == london_open_hour).fillna(False)

    exits = (exit_time | revert | forced_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits