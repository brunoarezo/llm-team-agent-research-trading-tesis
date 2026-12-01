import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 300, "int"),   # ventana de la SMA de tendencia larga (en barras de 1h)
    "calm_k": (0.5, 3.0, "float"),  # multiplicador de la volatilidad de sesion para el filtro de calma
    "vol_win": (10, 60, "int"),    # numero de sesiones previas usadas para medir la volatilidad de sesion
}


def _build(df, trend_n, calm_k, vol_win):
    """Calcula, sin usar informacion futura, todos los componentes de la estrategia.

    - sma_trend: media movil simple del cierre (filtro de tendencia larga).
    - session_open: precio de apertura de la sesion de contado a la que pertenece
      cada barra (se obtiene con la primera barra del propio dia, es decir, con
      informacion ya conocida en el momento de cada barra de ese dia).
    - intraday_ret: retorno acumulado desde la apertura de la sesion hasta el
      cierre de la barra actual.
    - is_open_bar / is_close_bar: marcan, usando solo la hora de la propia
      marca temporal de la barra (informacion de calendario conocida de
      antemano, no datos de precio futuros), la primera y la ultima barra de
      cada sesion de contado. La hora de cierre/apertura no se optimiza: se
      deduce una sola vez de la granularidad horaria propia del dataset.
    - session_vol: desviacion tipica movil de los retornos de sesion de las
      'vol_win' sesiones ANTERIORES (se excluye la sesion en curso mediante un
      desplazamiento hacia atras, shift(1), que solo usa el pasado).
    """
    idx = df.index
    hours = idx.hour

    open_hour = int(hours.min())
    close_hour = int(hours.max())

    is_open_bar = pd.Series(hours == open_hour, index=idx)
    is_close_bar = pd.Series(hours == close_hour, index=idx)

    # Tendencia larga: SMA calculada solo con barras cerradas (incluida la actual).
    sma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()

    # Apertura de la sesion de contado a la que pertenece cada barra: se toma
    # el "open" de la primera barra de ese mismo dia (siempre pasado o
    # presente respecto de cualquier barra posterior del mismo dia).
    day_id = idx.normalize()
    session_open = df.groupby(day_id)["open"].transform("first")

    # Retorno acumulado desde la apertura de la sesion hasta el cierre de la
    # barra actual (usa solo el open de una barra anterior/actual y el close
    # de la barra actual).
    intraday_ret = df["close"] / session_open - 1.0

    # Serie de retornos de sesion, muestreada solo en las barras de cierre.
    session_ret_at_close = intraday_ret.where(is_close_bar)
    close_only = session_ret_at_close.dropna()

    # Volatilidad de sesion: std movil de las 'vol_win' sesiones previas.
    # El shift(1) desplaza hacia el PASADO (permitido), de modo que la sesion
    # que se esta evaluando nunca entra en su propio umbral de calma.
    session_vol_close = close_only.rolling(vol_win, min_periods=vol_win).std().shift(1)
    session_vol = session_vol_close.reindex(idx)

    return {
        "sma_trend": sma_trend,
        "session_open": session_open,
        "intraday_ret": intraday_ret,
        "session_vol": session_vol,
        "is_open_bar": is_open_bar,
        "is_close_bar": is_close_bar,
    }


def indicators(df, trend_n, calm_k, vol_win):
    parts = _build(df, trend_n, calm_k, vol_win)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = parts["sma_trend"]
    out["session_open"] = parts["session_open"]
    out["intraday_ret"] = parts["intraday_ret"]
    out["session_vol"] = parts["session_vol"]
    out["calm_threshold"] = calm_k * parts["session_vol"]
    out["is_open_bar"] = parts["is_open_bar"].astype(int)
    out["is_close_bar"] = parts["is_close_bar"].astype(int)
    return out


def generate_signals(df, trend_n, calm_k, vol_win):
    parts = _build(df, trend_n, calm_k, vol_win)

    sma_trend = parts["sma_trend"]
    intraday_ret = parts["intraday_ret"]
    session_vol = parts["session_vol"]
    is_open_bar = parts["is_open_bar"]
    is_close_bar = parts["is_close_bar"]

    trend_ok = df["close"] > sma_trend
    calm_ok = intraday_ret.abs() <= (calm_k * session_vol)
    has_data = sma_trend.notna() & session_vol.notna()

    entries = (is_close_bar & trend_ok & calm_ok & has_data).fillna(False).astype(bool)

    # Salida incondicional en la primera barra de la siguiente sesion de
    # contado: una sola noche de exposicion por operacion.
    exits = is_open_bar.fillna(False).astype(bool)

    return entries, exits