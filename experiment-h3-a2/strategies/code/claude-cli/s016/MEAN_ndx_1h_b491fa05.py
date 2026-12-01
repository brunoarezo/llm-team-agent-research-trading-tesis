import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (8, 11, "int"),
    "hora_cierre": (14, 17, "int"),
    "q_umbral": (0.0015, 0.0100, "float"),
    "atr_period": (20, 80, "int"),
    "atr_mult": (0.2, 1.0, "float"),
}


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=atr_period, min_periods=atr_period).mean()


def _as_of(values, mask):
    # Mantiene el ultimo valor observado en las barras donde mask es True,
    # propagado hacia adelante. Nunca usa informacion futura porque ffill
    # solo repite el ultimo dato YA conocido.
    return values.where(mask).ffill()


def indicators(df, hora_apertura, hora_cierre, q_umbral, atr_period, atr_mult):
    hora_apertura = int(hora_apertura)
    hora_cierre = int(hora_cierre)
    atr_period = int(atr_period)

    hour = pd.Series(df.index.hour, index=df.index)

    is_pre_open = hour == (hora_apertura - 1)      # ultima barra antes de la apertura de contado NY
    is_first_hour = hour == hora_apertura            # primera hora de contado
    is_entry_bar = hour == (hora_apertura + 1)       # segunda barra de la sesion (apertura de esta barra = punto de entrada)
    is_cash_close_bar = hour == hora_cierre          # ultima barra de contado del dia
    is_cash_session = (hour >= hora_apertura) & (hour <= hora_cierre)

    atr = _atr(df, atr_period)

    # Cierre de contado del dia mas reciente ya conocido (se actualiza en cuanto
    # cierra la barra de cierre de cada dia; antes de eso sigue mostrando el de ayer).
    prev_cash_close = _as_of(df["close"], is_cash_close_bar)

    # Cierre de la barra previa a la apertura (retorno nocturno), y datos de la
    # primera hora de contado, tal como quedan disponibles tras cerrar cada barra.
    pre_open_close = _as_of(df["close"], is_pre_open)
    first_hour_open = _as_of(df["open"], is_first_hour)
    first_hour_close = _as_of(df["close"], is_first_hour)
    first_hour_low = _as_of(df["low"], is_first_hour)

    overnight_return = pre_open_close / prev_cash_close - 1.0
    first_hour_red = (first_hour_close < first_hour_open).astype(float)
    stop_level = first_hour_low - atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["overnight_return"] = overnight_return
    out["prev_cash_close"] = prev_cash_close
    out["pre_open_close"] = pre_open_close
    out["first_hour_open"] = first_hour_open
    out["first_hour_close"] = first_hour_close
    out["first_hour_low"] = first_hour_low
    out["first_hour_red"] = first_hour_red
    out["stop_level"] = stop_level
    out["is_entry_bar"] = is_entry_bar.astype(float)
    out["is_cash_session"] = is_cash_session.astype(float)
    out["is_cash_close_bar"] = is_cash_close_bar.astype(float)
    return out


def generate_signals(df, hora_apertura, hora_cierre, q_umbral, atr_period, atr_mult):
    ind = indicators(df, hora_apertura, hora_cierre, q_umbral, atr_period, atr_mult)

    # Setup: desplazamiento nocturno negativo marcado + la primera hora de
    # contado extiende la caida (cierra por debajo de su propia apertura).
    setup_ok = (ind["overnight_return"] < -q_umbral) & (ind["first_hour_red"] > 0.5)
    entries = (ind["is_entry_bar"] > 0.5) & setup_ok

    recovered = df["close"] >= ind["prev_cash_close"]          # recupera el cierre del dia anterior
    stopped = df["close"] < ind["stop_level"]                  # stop por cierre horario
    session_end = ind["is_cash_close_bar"] > 0.5                # cierre de la sesion americana
    in_session = ind["is_cash_session"] > 0.5

    exits = in_session & (session_end | recovered | stopped)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits