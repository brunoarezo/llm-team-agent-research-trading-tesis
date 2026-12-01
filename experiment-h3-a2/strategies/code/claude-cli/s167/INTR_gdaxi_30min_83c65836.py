import pandas as pd
import numpy as np

# --- Espacio de parámetros -------------------------------------------------
# entry_hour : hora (24h) de la barra de "fijación" cuyo cierre marca el sesgo
#              diario contra el que se compara la ruptura (dentro de la tarde
#              europea, antes del cierre oficial de Xetra a las 17:30 CET).
# trend_n    : longitud de la media móvil de tendencia de fondo.
# bias_atr   : múltiplo de ATR(14) que debe superar el retorno de sesión para
#              considerarlo un sesgo "con cuerpo".
# stop_atr   : múltiplo de ATR(14) para el stop de protección bajo la entrada.
PARAM_SPACE = {
    "entry_hour": (14, 17, "int"),
    "trend_n": (10, 60, "int"),
    "bias_atr": (0.1, 1.5, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}

# ATR fijo a 14 periodos de 30min, tal como especifica la idea (no es un
# parámetro libre porque forma parte de la definición del setup, no de su
# calibración).
_ATR_N = 14

# Hora/minuto de la subasta oficial de cierre de Xetra: hecho de calendario
# conocido de antemano, no derivado de los datos, por lo que usarlo para
# detectar la barra de cierre forzado no introduce información futura.
_CLOSE_HOUR = 17
_CLOSE_MINUTE = 30


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, entry_hour, trend_n, bias_atr, stop_atr):
    tr = _true_range(df)
    atr = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()

    trend_ma = df["close"].rolling(trend_n, min_periods=trend_n).mean()

    # Cierre del primer bar de cada día de sesión. transform("first") solo
    # toma el valor de la barra MÁS TEMPRANA de cada día: para cualquier
    # barra posterior de ese día es un dato estrictamente pasado, y para la
    # propia primera barra es su propio valor actual, nunca uno futuro.
    day = df.index.normalize()
    first_close = df.groupby(day)["close"].transform("first")

    session_return = df["close"] - first_close
    bias_threshold = bias_atr * atr

    hour = df.index.hour
    minute = df.index.minute
    is_fixing_bar = (hour == entry_hour) & (minute == 0)
    is_session_close_bar = (hour == _CLOSE_HOUR) & (minute == _CLOSE_MINUTE)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["trend_ma"] = trend_ma
    out["session_return"] = session_return
    out["bias_threshold"] = bias_threshold
    out["is_fixing_bar"] = is_fixing_bar.astype(float)
    out["is_session_close_bar"] = is_session_close_bar.astype(float)
    return out


def generate_signals(df, entry_hour, trend_n, bias_atr, stop_atr):
    ind = indicators(df, entry_hour, trend_n, bias_atr, stop_atr)

    atr = ind["atr"]
    trend_ma = ind["trend_ma"]
    session_return = ind["session_return"]
    bias_threshold = ind["bias_threshold"]
    is_fixing_bar = ind["is_fixing_bar"].astype(bool)
    is_session_close_bar = ind["is_session_close_bar"].astype(bool)

    close = df["close"]

    # Condición en la barra de fijación: sesgo positivo con cuerpo (supera
    # bias_atr x ATR) y flujo de cierre a favor de la tendencia de fondo.
    condition = (
        is_fixing_bar
        & (session_return > 0)
        & (session_return > bias_threshold)
        & (close > trend_ma)
        & atr.notna()
        & trend_ma.notna()
    )

    # "Entrada al abrir la barra siguiente": desplazamos la condición un bar
    # hacia adelante en el tiempo (usa solo el valor de la barra ANTERIOR,
    # nunca futuro) para que la señal de entrada caiga sobre la barra que se
    # abre justo después de confirmarse el sesgo.
    entries_signal = condition.shift(1, fill_value=False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_ = df["open"].values
    low_ = df["low"].values
    atr_vals = atr.values
    fixing_close_bar = is_session_close_bar.values
    entries_signal_vals = entries_signal.values

    in_position = False
    stop_price = None

    for i in range(n):
        if not in_position:
            if entries_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = open_[i]
                # ATR conocido en la propia barra de fijación (i-1), es decir
                # antes de que se ejecute la entrada en la apertura de i.
                atr_at_entry = atr_vals[i - 1] if i > 0 else np.nan
                if np.isnan(atr_at_entry):
                    atr_at_entry = 0.0
                stop_price = entry_price - stop_atr * atr_at_entry
        else:
            hit_stop = low_[i] <= stop_price
            forced_close = fixing_close_bar[i] or (i == n - 1)
            if hit_stop or forced_close:
                exits.iloc[i] = True
                in_position = False
                stop_price = None

    return entries, exits