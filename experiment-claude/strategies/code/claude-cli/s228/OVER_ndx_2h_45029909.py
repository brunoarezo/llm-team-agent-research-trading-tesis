import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "med_n": (10, 60, "int"),
    "hold_bars": (1, 15, "int"),
}

# Hora fija (no optimizable) del cierre de la sesión de contado de Nueva York.
# Se asume que el índice de df está expresado en hora de mercado (America/New_York).
# No es un parámetro ajustable: es un dato de calendario conocido de antemano,
# igual que "el mercado cierra a las 16:00", no información derivada de los datos.
_CLOSE_HOUR = 16


def indicators(df, vol_n, med_n, hold_bars):
    # Retorno logarítmico barra a barra, usando solo información hasta t.
    log_ret = np.log(df["close"] / df["close"].shift(1))

    # Volatilidad realizada: desviación estándar de los últimos vol_n retornos.
    realized_vol = log_ret.rolling(vol_n, min_periods=vol_n).std()

    # Mediana móvil de esa volatilidad realizada sobre las últimas med_n barras,
    # usada como referencia de estado (alta/baja vol relativa al régimen reciente).
    vol_median = realized_vol.rolling(med_n, min_periods=med_n).median()

    # Marca de barra de cierre de la sesión de contado de NY (hora fija, no ajustable).
    is_session_close = pd.Series(
        df.index.hour == _CLOSE_HOUR, index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["is_session_close"] = is_session_close
    # hold_bars no genera un indicador continuo propio: solo desplaza la salida
    # respecto de la entrada (ver generate_signals), por lo que se expone aquí
    # de forma informativa como referencia constante.
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, vol_n, med_n, hold_bars):
    ind = indicators(df, vol_n, med_n, hold_bars)

    # Estado de volatilidad baja: la vol realizada actual está por debajo de
    # su propia mediana móvil reciente. Comparación puntual, sin usar futuro.
    low_vol_state = ind["realized_vol"] < ind["vol_median"]

    entries = (ind["is_session_close"] & low_vol_state).fillna(False)
    entries = entries.astype(bool)

    # La salida ocurre hold_bars barras después de cada entrada: se logra
    # desplazando la señal de entrada hacia adelante en el tiempo (shift
    # positivo = usar el pasado), nunca mirando información futura.
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits