import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_sem": (0.5, 3.0, "float"),
    "entrada_k": (0.2, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, umbral_sem, entrada_k, n_atr, hold_max):
    """
    Devuelve los valores continuos intermedios:
      - atr: ATR causal de n_atr barras
      - prev_week_close: cierre de la última barra de la semana natural
        previa YA COMPLETADA (constante durante toda la semana en curso)
      - prev_week_return: retorno de esa semana previa completada frente
        a la semana anterior a ella
      - prev_week_vol: desviación típica de los últimos 52 retornos
        semanales completados (excluye la semana previa a la actual)
      - z: prev_week_return estandarizado por prev_week_vol
      - entry_level: nivel de disparo de entrada
        (prev_week_close - entrada_k * atr)
    Todo se construye únicamente con información ya cerrada al momento
    de cada barra (semanas completadas, ventanas móviles hacia atrás).
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    # Semana natural: cada barra pertenece a un periodo semanal (W-SUN).
    week_period = df.index.to_period("W")

    # Cierre de la última barra observada en cada semana (a nivel semanal).
    week_last_close = df.groupby(week_period)["close"].last()
    week_return = week_last_close.pct_change()
    week_vol = week_return.rolling(52, min_periods=20).std()

    # Desplazamos UNA semana: el valor que corresponde a la semana en
    # curso es el de la semana previa ya cerrada (sin fuga de información).
    prev_week_close_lvl = week_last_close.shift(1)
    prev_week_return_lvl = week_return.shift(1)
    prev_week_vol_lvl = week_vol.shift(1)

    prev_week_close = pd.Series(
        week_period.map(prev_week_close_lvl), index=df.index
    )
    prev_week_return = pd.Series(
        week_period.map(prev_week_return_lvl), index=df.index
    )
    prev_week_vol = pd.Series(
        week_period.map(prev_week_vol_lvl), index=df.index
    )

    z = prev_week_return / prev_week_vol.replace(0, np.nan)

    entry_level = prev_week_close - entrada_k * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_week_close"] = prev_week_close
    out["prev_week_return"] = prev_week_return
    out["prev_week_vol"] = prev_week_vol
    out["z"] = z
    out["entry_level"] = entry_level
    return out


def generate_signals(df, umbral_sem, entrada_k, n_atr, hold_max):
    ind = indicators(df, umbral_sem, entrada_k, n_atr, hold_max)

    close = df["close"].to_numpy()
    prev_week_close = ind["prev_week_close"].to_numpy()
    entry_level = ind["entry_level"].to_numpy()
    z = ind["z"].to_numpy()

    week_period = df.index.to_period("W")

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    last_entered_week = None  # evita más de una entrada por semana armada

    for i in range(n):
        valid = (
            not np.isnan(z[i])
            and not np.isnan(entry_level[i])
            and not np.isnan(prev_week_close[i])
        )
        armed = valid and (z[i] < -umbral_sem)

        if in_position:
            bars_held = i - entry_bar
            if close[i] > prev_week_close[entry_bar] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                entry_bar = -1
            continue

        wk = week_period[i]
        if armed and last_entered_week != wk and close[i] < entry_level[i]:
            entries[i] = True
            in_position = True
            entry_bar = i
            last_entered_week = wk

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )