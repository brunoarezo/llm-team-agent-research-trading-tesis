import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_corte": (12, 22, "int"),
    "umbral_debilidad": (0.1, 2.0, "float"),
    "lookback_rango": (5, 60, "int"),
    "hold_bars": (1, 6, "int"),
}


def _daily_keys(df):
    return pd.Series(df.index.date, index=df.index)


def indicators(df, hora_corte, umbral_debilidad, lookback_rango, hold_bars):
    date_key = _daily_keys(df)

    # Apertura del día (conocida desde la primera barra de la sesión)
    day_open = df.groupby(date_key)["open"].transform("first")

    # Retorno acumulado intradía desde la apertura hasta el cierre de la barra actual
    running_return = df["close"] / day_open - 1.0

    # Máximo de la mañana: máximo acumulado (expanding) dentro del día, solo con barras ya cerradas
    morning_high = df.groupby(date_key)["high"].cummax()

    # Rango diario (en pct de la apertura) agregado por día, usando SOLO días ya completos
    daily = df.assign(_d=date_key).groupby("_d").agg(
        day_open=("open", "first"),
        day_high=("high", "max"),
        day_low=("low", "min"),
    )
    daily["range_pct"] = (daily["day_high"] - daily["day_low"]) / daily["day_open"]
    # shift(1): el promedio de rango de un día solo puede usar días ESTRICTAMENTE anteriores
    daily["avg_range"] = (
        daily["range_pct"]
        .rolling(lookback_rango, min_periods=lookback_rango)
        .mean()
        .shift(1)
    )

    avg_range = date_key.map(daily["avg_range"])
    threshold = umbral_debilidad * avg_range

    is_cutoff_hour = (df.index.hour == hora_corte).astype(int)

    out = pd.DataFrame(
        {
            "running_return": running_return,
            "morning_high": morning_high,
            "avg_range": avg_range,
            "threshold": threshold,
            "is_cutoff_hour": is_cutoff_hour,
        },
        index=df.index,
    )
    # hold_bars no afecta valores continuos de este indicador, solo la lógica de salida,
    # pero se declara para respetar el contrato de parámetros explícitos.
    _ = hold_bars
    return out


def generate_signals(df, hora_corte, umbral_debilidad, lookback_rango, hold_bars):
    n = len(df)
    ind = indicators(df, hora_corte, umbral_debilidad, lookback_rango, hold_bars)

    hours = df.index.hour.values
    running_return = ind["running_return"].values
    threshold = ind["threshold"].values
    morning_high = ind["morning_high"].values
    close = df["close"].values

    date_key = _daily_keys(df)
    pos = np.arange(n)
    last_pos_per_day = pd.Series(pos, index=df.index).groupby(date_key).transform("last").values

    valid_threshold = ~np.isnan(threshold)
    entry_condition = (hours == hora_corte) & valid_threshold & (running_return < -threshold)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_positions = np.where(entry_condition)[0]

    for i in entry_positions:
        day_end = last_pos_per_day[i]
        target_hold = min(i + hold_bars, day_end)

        mh = morning_high[i]
        exit_pos = target_hold
        for j in range(i + 1, target_hold + 1):
            if close[j] > mh:
                exit_pos = j
                break

        entries[i] = True
        exits[exit_pos] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits