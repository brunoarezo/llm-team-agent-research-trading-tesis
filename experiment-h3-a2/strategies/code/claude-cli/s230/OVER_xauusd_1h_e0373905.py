import pandas as pd
import numpy as np

# Hora fija (declarada, no parametrizada) que representa el cierre de la sesión
# americana / apertura del tramo asiático. Se asume índice horario en UTC:
# 17:00 hora de Nueva York (EST) equivale aproximadamente a las 21:00 UTC.
SESSION_CLOSE_HOUR = 21

PARAM_SPACE = {
    "n_sma": (10, 100, "int"),
    "hold_bars": (6, 20, "int"),
}


def indicators(df, n_sma, hold_bars):
    close = df["close"]

    # Media larga usada como filtro de régimen (única condición de estado).
    sma = close.rolling(window=n_sma, min_periods=n_sma).mean()

    # Distancia continua del precio respecto de la media, para poder auditar
    # el filtro sin depender solo de la señal booleana final.
    dist_to_sma = close - sma

    # Marca de la barra cuyo cierre coincide con el cierre de la sesión
    # americana (hora fija, calculada solo con información de la propia barra).
    is_session_close = (df.index.hour == SESSION_CLOSE_HOUR).astype(int)
    is_session_close = pd.Series(is_session_close, index=df.index)

    # Volatilidad realizada sobre una ventana retrospectiva de hold_bars
    # barras (causal, sin usar información futura). Es puramente informativa:
    # da contexto sobre la magnitud del movimiento que cubre la tenencia.
    realized_vol_hold = close.diff().abs().rolling(
        window=hold_bars, min_periods=hold_bars
    ).mean()

    out = pd.DataFrame(
        {
            "sma": sma,
            "dist_to_sma": dist_to_sma,
            "is_session_close": is_session_close,
            "realized_vol_hold": realized_vol_hold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_sma, hold_bars):
    ind = indicators(df, n_sma, hold_bars)

    close = df["close"]
    sma = ind["sma"]
    is_session_close = ind["is_session_close"].astype(bool)

    # Condición de estado: el oro no debe estar por debajo de su media larga.
    above_regime = close > sma

    # Entrada incondicional en todo día hábil, solo en la barra de cierre
    # de la sesión americana, sujeta al filtro de régimen.
    entries = (is_session_close & above_regime).fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras después de cada entrada, cubriendo
    # el desarrollo del tramo asiático hasta la apertura europea. No usa
    # información futura: cada valor de exits en la barra i depende del valor
    # de entries en la barra i - hold_bars.
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits