import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "vol_q": (0.8, 2.5, "float"),
    "vol_med_n": (100, 400, "int"),
}


def _session_hour_flags(df):
    hours = df.index.hour
    # Sesión de contado EE.UU.: 09:30-16:00 ET. En barras de 1h ancladas en
    # hora en punto, la primera barra de la sesión es la de las 10:00 (cierra
    # el tramo 09:30-10:00) y la última es la de las 16:00 (cierra el tramo
    # 15:00-16:00).
    is_first_bar = hours == 10
    is_last_bar = hours == 16
    return is_first_bar, is_last_bar


def indicators(df, vol_n, vol_q, vol_med_n):
    close = df["close"]
    is_first_bar, is_last_bar = _session_hour_flags(df)

    # Serie de cierres diarios de contado (cierre de la última barra de cada
    # sesión), construida solo con información ya conocida en cada barra.
    daily_close = close.where(is_last_bar).ffill()

    # Retornos log de cierre a cierre diario, calculados sobre esa serie ya
    # rellenada hacia adelante (sin mirar al futuro: en cada instante
    # daily_close solo contiene el último cierre diario confirmado).
    log_daily_close = np.log(daily_close)
    daily_ret = log_daily_close.diff()

    # Volatilidad realizada reciente (desviación estándar de los retornos
    # diarios sobre una ventana móvil de vol_n "cierres diarios" vistos,
    # aplicada sobre la serie horaria ya expandida -> es constante durante
    # cada sesión y se actualiza cuando cierra la sesión).
    realized_vol = daily_ret.rolling(vol_n, min_periods=vol_n).std()

    # Mediana móvil de esa volatilidad realizada sobre una ventana larga,
    # para definir el régimen "normal" de referencia.
    vol_median = realized_vol.rolling(vol_med_n, min_periods=vol_med_n).median()

    vol_ratio = realized_vol / vol_median

    out = pd.DataFrame(index=df.index)
    out["daily_close"] = daily_close
    out["daily_ret"] = daily_ret
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    return out


def generate_signals(df, vol_n, vol_q, vol_med_n):
    ind = indicators(df, vol_n, vol_q, vol_med_n)

    is_first_bar = ind["is_first_bar"] > 0
    is_last_bar = ind["is_last_bar"] > 0

    low_vol_regime = ind["vol_ratio"] < vol_q

    # Entrada: cierre de la última barra de 1h de la sesión de contado,
    # solo si el régimen de volatilidad reciente está por debajo del umbral
    # relativo a su mediana de largo plazo. Todo calculado con datos ya
    # cerrados en esa misma barra (realized_vol y vol_median usan solo
    # retornos diarios pasados, sin fuga hacia el futuro).
    entries = is_last_bar & low_vol_regime & ind["vol_ratio"].notna()

    # Salida: cierre de la primera barra de 1h de la siguiente sesión de
    # contado, incondicional (una noche por operación, sin stop ni objetivo).
    exits = is_first_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits