import pandas as pd

PARAM_SPACE = {
    "ret_max": (-0.02, 0.08, "float"),
    "sma_largo": (10, 100, "int"),
    "hold_bars": (1, 15, "int"),
    "tp": (0.005, 0.05, "float"),
    "sl": (0.005, 0.05, "float"),
}


def indicators(df, ret_max, sma_largo, hold_bars, tp, sl):
    close = df["close"]
    idx = df.index

    # Día de la semana y hora del PROPIO timestamp de la barra: son atributos
    # ya conocidos en el instante en que la barra cierra, no información
    # futura. Con velas de 4h alineadas a la rejilla 00/04/08/12/16/20, la
    # última vela de la sesión diaria es la que abre a las 20:00. El viernes,
    # esa es la última barra antes del cierre de fin de semana. La hora es
    # fija (una constante de la rejilla horaria del timeframe), no un
    # parámetro de corte intradía.
    dayofweek = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    is_friday_close = (dayofweek == 4) & (hour == 20)

    # Cierre del viernes: solo se rellena hacia adelante (ffill), es decir,
    # cada barra "hereda" el último cierre de viernes YA OCURRIDO. Nunca se
    # usa bfill/interpolate ni se mira una barra posterior.
    friday_close = close.where(is_friday_close)
    friday_close_ffill = friday_close.ffill()

    # Cierre del viernes ANTERIOR: se toma el valor ffill de la barra previa
    # (shift(1), es decir, un paso hacia el pasado) y se vuelve a rellenar
    # hacia adelante. En la barra que es "viernes actual", esto captura el
    # cierre de la semana anterior, sin usar el propio valor de la barra
    # actual ni ninguna barra futura.
    prev_friday_close = friday_close_ffill.shift(1).ffill()

    week_return = friday_close_ffill / prev_friday_close - 1

    sma = close.rolling(sma_largo, min_periods=sma_largo).mean()

    out = pd.DataFrame(index=idx)
    out["is_friday_close"] = is_friday_close.astype(float)
    out["week_return"] = week_return
    out["sma"] = sma
    return out


def generate_signals(df, ret_max, sma_largo, hold_bars, tp, sl):
    close = df["close"]
    ind = indicators(df, ret_max, sma_largo, hold_bars, tp, sl)

    is_friday_close = ind["is_friday_close"].astype(bool)
    week_return = ind["week_return"]
    sma = ind["sma"]

    entries = (
        is_friday_close
        & week_return.notna()
        & (week_return < ret_max)
        & sma.notna()
        & (close > sma)
    )
    entries = entries.fillna(False)

    # Identificador de posición: aumenta en cada entrada y se mantiene
    # constante hasta la siguiente. Con eso, "bars_since_entry" cuenta barras
    # transcurridas desde la última entrada usando solo cummulativos hacia
    # atrás (cumsum/cumcount), nunca información futura.
    entry_id = entries.astype(int).cumsum()
    has_position = entry_id > 0
    bars_since_entry = entry_id.groupby(entry_id).cumcount()
    bars_since_entry = bars_since_entry.where(has_position, -1)

    entry_price = close.where(entries).ffill()
    cum_return = close / entry_price - 1

    exit_hold = has_position & (bars_since_entry >= hold_bars)
    exit_tp = has_position & (bars_since_entry >= 1) & (cum_return >= tp)
    exit_sl = has_position & (bars_since_entry >= 1) & (cum_return <= -sl)

    exits = (exit_hold | exit_tp | exit_sl).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits