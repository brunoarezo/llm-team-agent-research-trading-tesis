import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (5, 40, "int"),
    "n_vol_day": (3, 15, "int"),
    "k": (0.5, 3.0, "float"),
    "q": (0.1, 0.5, "float"),
    "bars_per_session": (5, 9, "int"),
}


def _session_position(n, bars_per_session):
    # posicion de la barra dentro de la sesion (0 = primera, bars_per_session-1 = ultima)
    idx = np.arange(n)
    return idx % bars_per_session


def indicators(df, n_vol, n_vol_day, k, q, bars_per_session):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    n = len(df)

    pos_in_session = _session_position(n, bars_per_session)
    is_last_bar = pos_in_session == (bars_per_session - 1)
    is_first_bar = pos_in_session == 0

    # retorno horario (barra actual vs cierre anterior), usando solo info ya cerrada
    ret = close.pct_change()

    # desvest rodante de retornos horarios (N observaciones), ya cerrada al llegar a la barra actual
    ret_std = ret.rolling(n_vol, min_periods=n_vol).std()

    # posicion del cierre dentro del rango de la barra (close - low) / (high - low)
    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    # retorno de la barra actual vs su propia apertura (para capturar la forma de la barra de cierre)
    bar_ret = (close - df["open"]) / df["open"]

    # volumen medio rodante de las ULTIMAS barras del dia (N_vol_day observaciones de la barra "last bar")
    # se construye solo con historia de barras previas que fueron "last bar"
    last_bar_volume = volume.where(is_last_bar)
    last_bar_vol_mean = last_bar_volume.ffill().shift(1).rolling(n_vol_day, min_periods=n_vol_day).mean()
    # (ffill solo para propagar el ultimo volumen de cierre conocido hacia adelante sin usar futuro,
    #  y shift(1) asegura que la barra actual no se auto-incluya)

    # retorno acumulado de la sesion hasta la barra anterior a la ultima (excluye la propia barra B)
    # se reconstruye con el close de la primera barra de cada sesion
    first_bar_close = close.where(is_first_bar).ffill()
    session_ret_prev = (close.shift(1) - first_bar_close.shift(1)) / first_bar_close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["pos_in_session"] = pos_in_session
    out["is_last_bar"] = is_last_bar.astype(int)
    out["is_first_bar"] = is_first_bar.astype(int)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["close_pos"] = close_pos
    out["bar_ret"] = bar_ret
    out["last_bar_vol_mean"] = last_bar_vol_mean
    out["session_ret_prev"] = session_ret_prev
    out["volume"] = volume
    return out


def generate_signals(df, n_vol, n_vol_day, k, q, bars_per_session):
    ind = indicators(df, n_vol, n_vol_day, k, q, bars_per_session)

    is_last_bar = ind["is_last_bar"] == 1
    cond_a = ind["close_pos"] < q
    cond_b = ind["bar_ret"] < (-k * ind["ret_std"])
    cond_c = ind["volume"] > ind["last_bar_vol_mean"]
    cond_d = ind["session_ret_prev"] > (-2 * k * ind["ret_std"])

    entries = is_last_bar & cond_a & cond_b & cond_c & cond_d
    entries = entries.fillna(False)

    # salida: al cierre de la barra inmediatamente siguiente (primera barra de la sesion siguiente)
    exits = entries.shift(1).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits