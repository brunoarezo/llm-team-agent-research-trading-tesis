import pandas as pd
import numpy as np

# Hora institucional fija del cierre de contado de Fráncfort (XETRA cierra
# ~17:30 CET/CEST, por lo que la última barra horaria completa de la sesión
# de contado es la que arranca a las 17:00). Es una constante de calendario,
# no un parámetro optimizable ni un valor derivado de los datos: no se
# calcula a partir de ninguna barra futura, solo de la marca de tiempo de la
# propia barra que se está evaluando.
FRANKFURT_LAST_HOUR = 17

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),
    "hold_bars": (1, 3, "int"),
}


def indicators(df, ma_n, hold_bars):
    close = df["close"]

    # Media móvil simple sobre barras ya cerradas: en cada barra t solo usa
    # cierres conocidos hasta t (rolling estándar, sin center=True).
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    close_vs_sma = close - sma

    # Marca la barra que cierra la sesión de contado europea usando
    # únicamente la hora de la propia barra (dato ya conocido en el momento
    # de esa barra), nunca comparando con la barra siguiente.
    bar_hour = pd.Series(df.index.hour, index=df.index)
    is_session_close_bar = (bar_hour == FRANKFURT_LAST_HOUR).astype(float)

    # hold_bars no participa en el cálculo del indicador continuo (solo fija
    # el desplazamiento de la salida en generate_signals), pero se declara
    # explícitamente para respetar el contrato de nombres.
    _ = hold_bars

    out = pd.DataFrame(
        {
            "sma": sma,
            "close_vs_sma": close_vs_sma,
            "bar_hour": bar_hour.astype(float),
            "is_session_close_bar": is_session_close_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, hold_bars):
    ind = indicators(df, ma_n, hold_bars)
    close = df["close"]

    sma = ind["sma"]
    is_session_close_bar = ind["is_session_close_bar"] == 1.0

    # Régimen: cierre por encima de la SMA de barras ya cerradas. Se exige
    # sma.notna() para no operar mientras la ventana aún no está completa.
    regime_ok = (close > sma) & sma.notna()

    entries = (is_session_close_bar & regime_ok).fillna(False).astype(bool)

    # Salida incondicional hold_bars barras después de la entrada. shift()
    # con desplazamiento positivo solo mira hacia atrás en el tiempo (la
    # señal de salida en t depende de si hubo entrada en t - hold_bars), por
    # lo que no introduce información futura.
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits