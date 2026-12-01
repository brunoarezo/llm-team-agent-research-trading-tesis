import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Patron de hora del dia en gbpusd 30min: prima de tenencia en la ventana de
# solapamiento Londres-Nueva York.
#
# Tesis: en el solapamiento Londres-NY llega flujo de ordenes corporativas y
# de fondos que se ejecuta por calendario, no por valoracion. Si ese flujo
# llega en la misma direccion en que ya veniamos moviendonos durante la
# sesion europea (continuacion), sostener una posicion larga un numero fijo
# de barras tras la entrada captura esa prima de tenencia. Se filtra ademas
# por un repunte de volumen respecto a la media reciente, como proxy de que
# el flujo institucional realmente esta presente en esa barra.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "hora_entrada": (9, 17, "int"),    # hora (0-23) de la barra cerrada; el solapamiento Londres-NY cae en este rango
    "sesion_n": (4, 20, "int"),        # barras de 30min hacia atras para medir el retorno de la sesion europea previa
    "hold_bars": (2, 20, "int"),       # barras que se mantiene la posicion tras la entrada
    "vol_lookback": (50, 200, "int"),  # ventana para la media movil de volumen de referencia
}


def indicators(df, hora_entrada, sesion_n, hold_bars, vol_lookback):
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)

    # Retorno acumulado desde hace 'sesion_n' barras cerradas (solo pasado).
    session_return = close / close.shift(sesion_n) - 1.0

    # Media movil de volumen sobre las ultimas 'vol_lookback' barras cerradas
    # (incluye la barra actual, ya cerrada; no usa informacion futura).
    volume_ma = volume.rolling(window=vol_lookback, min_periods=vol_lookback).mean()

    # Hora de la barra (0-23), a partir del indice de fecha.
    hour = pd.Series(df.index.hour, index=df.index, dtype="float64")

    out = pd.DataFrame(
        {
            "session_return": session_return,
            "volume": volume,
            "volume_ma": volume_ma,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, sesion_n, hold_bars, vol_lookback):
    ind = indicators(df, hora_entrada, sesion_n, hold_bars, vol_lookback)

    # (a) la barra cerrada cae en la hora objetivo del solapamiento.
    hour_match = ind["hour"].eq(float(hora_entrada))

    # (b) continuacion: retorno acumulado de la sesion europea previa positivo.
    session_positive = ind["session_return"] > 0.0

    # (c) volumen de la barra cerrada por encima de la media reciente.
    volume_above = ind["volume"] > ind["volume_ma"]

    # Todas las comparaciones anteriores devuelven False (no NaN) cuando algun
    # operando es NaN, asi que la combinacion ya es booleana pura; aun asi se
    # fuerza el tipo explicitamente para blindar el contrato.
    cond = hour_match & session_positive & volume_above
    cond = cond.fillna(False).astype(bool)

    entries = cond.copy()
    entries.iloc[:] = cond.to_numpy(dtype=bool)
    entries = pd.Series(entries.to_numpy(dtype=bool), index=df.index)

    # Salida por tiempo fijo: 'hold_bars' barras despues de cada entrada.
    # fill_value=False evita que el desplazamiento introduzca NaN al inicio
    # de la serie, lo que forzaria el dtype a 'object'.
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits