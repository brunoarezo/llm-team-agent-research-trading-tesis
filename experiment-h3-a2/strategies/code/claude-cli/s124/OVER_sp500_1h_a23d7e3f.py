import pandas as pd

PARAM_SPACE = {
    "close_hour": (10, 22, "int"),      # hora (en el índice) desde la que se considera "última hora" del viernes
    "k": (5, 60, "int"),                # nº de barras para la media de referencia
    "ret_threshold": (0.0, 1.5, "float"),  # caída mínima (%) intradía del viernes para disparar
    "hold_bars": (0, 5, "int"),         # barras extra tras la reapertura del lunes antes de salir
}


def indicators(df, close_hour, k, ret_threshold, hold_bars):
    close = df["close"]
    open_ = df["open"]

    dow = pd.Series(df.index.dayofweek, index=df.index)   # 0=lunes ... 4=viernes
    hour = pd.Series(df.index.hour, index=df.index)
    dow_prev = dow.shift(1)  # solo mira hacia atrás, no hay fuga de información futura

    # primera barra de cada viernes (transición hacia el viernes)
    friday_start = (dow == 4) & (dow_prev != 4)
    # precio de apertura de ese viernes, propagado hacia adelante SOLO con ffill (causal)
    friday_open = open_.where(friday_start).ffill()
    friday_return_pct = (close / friday_open - 1.0) * 100.0

    roll_mean = close.rolling(k, min_periods=k).mean()

    # ventana de "última hora" del viernes: corte de calendario (día de la semana) + hora
    is_friday_window = ((dow == 4) & (hour >= close_hour)).astype(float)

    # primera barra de cada lunes (reapertura tras el fin de semana)
    monday_open = ((dow == 0) & (dow_prev != 0)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["friday_return_pct"] = friday_return_pct
    out["roll_mean"] = roll_mean
    out["is_friday_window"] = is_friday_window
    out["monday_open"] = monday_open
    return out


def generate_signals(df, close_hour, k, ret_threshold, hold_bars):
    ind = indicators(df, close_hour, k, ret_threshold, hold_bars)
    close = df["close"]

    friday_window = ind["is_friday_window"] > 0.5

    # se cobra la prima si el viernes llega vendido: caída intradía del viernes
    # O el cierre está por debajo de su media de k barras (condición OR, nunca contradictoria)
    sold_off = (ind["friday_return_pct"] < -ret_threshold) | (close < ind["roll_mean"])

    entries = (friday_window & sold_off).fillna(False).astype(bool)

    monday_open_mask = ind["monday_open"] > 0.5
    # salida en la reapertura del lunes + hold_bars barras (shift positivo = solo pasado, causal)
    exits = monday_open_mask.shift(hold_bars, fill_value=False).fillna(False).astype(bool)

    return entries, exits