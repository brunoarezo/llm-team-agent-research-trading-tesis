import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (5, 40, "int"),
    "umbral_sesion": (0.0, 0.05, "float"),
    "hold_bars": (0, 15, "int"),
    "last_hour": (6, 22, "int"),
}


def _day_key(df):
    # Clave de día de calendario, solo depende del propio índice de cada fila.
    return pd.Series(df.index.date, index=df.index)


def indicators(df, n_vol, umbral_sesion, hold_bars, last_hour):
    close = df["close"]
    open_ = df["open"]

    day_key = _day_key(df)

    # Apertura de la primera barra del día: usa solo barras ya ocurridas
    # (la primera barra del día siempre es anterior o igual a la barra actual
    # dentro del mismo día, nunca una barra futura).
    day_open = df.groupby(day_key)["open"].transform("first")

    # Retornos horarios y volatilidad realizada: solo datos pasados (rolling).
    ret = close.pct_change()
    vol = ret.rolling(n_vol, min_periods=n_vol).std()

    # Mediana "histórica" de la volatilidad: ventana expanding -> en cada
    # barra solo usa observaciones pasadas (incluida ella misma), nunca
    # futuras.
    vol_median = vol.expanding(min_periods=max(50, n_vol * 2)).median()

    # Retorno de la sesión en curso hasta la barra actual (ya materializado).
    session_return = close / day_open - 1.0

    # Hora propia de cada barra: atributo intrínseco de su timestamp, no
    # depende de ninguna barra futura ni de agregados sobre el grupo-día.
    hour = pd.Series(df.index.hour, index=df.index)

    # Bandera de inicio de día: compara la barra actual contra la ANTERIOR
    # (shift positivo => pasado), nunca contra la siguiente.
    is_new_day = day_key.ne(day_key.shift(1)).fillna(True)

    out = pd.DataFrame(
        {
            "ret": ret,
            "vol": vol,
            "vol_median": vol_median,
            "session_return": session_return,
            "day_open": day_open,
            "hour": hour,
            "is_new_day": is_new_day.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_vol, umbral_sesion, hold_bars, last_hour):
    ind = indicators(df, n_vol, umbral_sesion, hold_bars, last_hour)

    # "Barra de cierre" del día: se identifica por su propia hora de reloj
    # (atributo fijo del timestamp de la barra), nunca comparando con la
    # fecha de la barra siguiente -> cero dependencia de datos futuros.
    is_closing_bar = ind["hour"] == last_hour

    vol_condition = (ind["vol"] > ind["vol_median"]).fillna(False)
    session_condition = (ind["session_return"] < umbral_sesion).fillna(False)

    entries = (is_closing_bar & vol_condition & session_condition).fillna(False)

    # Salida en la apertura de la primera barra del día siguiente
    # (is_new_day), opcionalmente desplazada hold_bars barras más adelante.
    # shift(hold_bars) con hold_bars >= 0 desplaza el valor HACIA ADELANTE
    # en el tiempo (retrasa la acción), nunca trae información del futuro.
    is_new_day = ind["is_new_day"].astype(bool)
    exits = is_new_day.shift(hold_bars, fill_value=False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits