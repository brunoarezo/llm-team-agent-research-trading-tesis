import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "gap_k": (0.3, 2.0, "float"),
    "conf_frac": (0.2, 0.8, "float"),
    "hold_max": (4, 12, "int"),
}


def _session_masks(df):
    hour = df.index.hour
    # Convención: el índice marca el INICIO del intervalo de cada barra.
    # La barra que "empieza a las 08:00" -> apertura_eu.
    is_open_eu = (hour == 8)
    # La barra cuyo intervalo "termina a las 17:00" es la que empieza a las 16:00 -> cierre_eu.
    is_close_eu = (hour == 16)
    is_session = (hour >= 9) & (hour <= 16)
    return hour, is_open_eu, is_close_eu, is_session


def indicators(df, vol_n, gap_k, conf_frac, hold_max):
    hour, is_open_eu, is_close_eu, is_session = _session_masks(df)

    # cierre_eu: se conoce en el instante en que cierra la barra 16:00-17:00
    # y se propaga SOLO hacia adelante (ffill), nunca hacia atrás -> causal.
    close_eu = df["close"].where(is_close_eu).ffill()

    # apertura_eu = open de la propia barra 08:00-09:00, dato contemporáneo
    # de esa misma fila (no futuro).
    log_open = np.log(df["open"])
    log_close_eu = np.log(close_eu)

    # gap solo está definido (no-NaN) en la fila de apertura europea; en el
    # resto de horas de la madrugada/noche NO se conoce todavía y queda NaN.
    gap = (log_open - log_close_eu).where(is_open_eu)

    # Serie de huecos nocturnos, uno por día, en el orden temporal en que se
    # producen (solo en filas de apertura europea).
    gap_daily = gap.dropna()
    min_p = max(5, vol_n // 3)
    # rolling en la propia sub-serie de aperturas: en cada apertura usa el
    # hueco de HOY (contemporáneo, ya conocido) y los vol_n-1 anteriores
    # (pasado). Nunca usa aperturas futuras.
    gap_daily_std = gap_daily.rolling(vol_n, min_periods=min_p).std()

    # Se realinea al índice completo y se propaga solo hacia adelante desde
    # cada apertura -> causal.
    gap_std = gap_daily_std.reindex(df.index).ffill()

    gap_z = gap / gap_std.replace(0.0, np.nan)
    gap_z = gap_z.where(is_open_eu)

    # Nivel de confirmación de absorción de inventario, calculado con el
    # rango de la propia barra de apertura (conocido al cerrarse esa barra).
    rng = df["high"] - df["low"]
    conf_level = (df["low"] + conf_frac * rng).where(is_open_eu)

    # Mínimo de la barra de apertura europea del día, propagado solo hacia
    # adelante durante el resto de la sesión (causal).
    low_open_eu = df["low"].where(is_open_eu).ffill()

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["gap_std"] = gap_std.where(is_open_eu)
    out["gap_z"] = gap_z
    out["conf_level"] = conf_level
    out["low_open_eu"] = low_open_eu
    out["is_open_eu"] = is_open_eu.astype(float)
    out["is_close_eu"] = is_close_eu.astype(float)
    out["is_session"] = is_session.astype(float)
    return out


def generate_signals(df, vol_n, gap_k, conf_frac, hold_max):
    ind = indicators(df, vol_n, gap_k, conf_frac, hold_max)
    hour, is_open_eu, is_close_eu, is_session = _session_masks(df)

    # Condición evaluada CON la barra 08:00-09:00 ya cerrada (toda su OHLC es
    # dato pasado/contemporáneo en esa fila): hueco nocturno anormalmente
    # negativo + no se ha extendido la caída durante esa primera barra.
    caida_nocturna = ind["gap_z"] < -gap_k
    confirmado = df["close"] > ind["conf_level"]
    señal_en_apertura = is_open_eu & caida_nocturna.fillna(False) & confirmado.fillna(False)

    # La orden se ejecuta en la apertura de la barra SIGUIENTE (09:00), es
    # decir, se usa la señal generada en la barra anterior ya cerrada -> causal.
    entries = señal_en_apertura.shift(1).fillna(False)
    entries = entries.astype(bool)

    # Salida por tiempo: en el cierre de la barra de 16:00-17:00 (cierre_eu).
    exit_time = is_close_eu

    # Salida por tiempo máximo en posición: hold_max barras después de la
    # barra en la que se generó cada entrada (usa una entrada pasada, causal).
    hold_exit = entries.shift(hold_max).fillna(False).astype(bool)

    # Salida por invalidación: el precio perfora el mínimo de la barra de
    # apertura europea del propio día (dato ya conocido y propagado solo
    # hacia adelante), restringido a horas de sesión.
    low_break = (df["close"] < ind["low_open_eu"]) & is_session
    invalid_exit = low_break.fillna(False)

    exits = (exit_time | hold_exit | invalid_exit).fillna(False)
    exits = exits.astype(bool)

    return entries, exits