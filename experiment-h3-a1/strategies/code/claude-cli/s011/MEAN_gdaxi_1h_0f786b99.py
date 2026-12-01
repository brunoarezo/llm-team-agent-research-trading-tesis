import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),        # ventana del ATR horario (referencia: 20)
    "k": (0.2, 2.5, "float"),            # umbral de desplazamiento normalizado (referencia: 0.8)
    "stop_mult": (0.1, 1.5, "float"),    # múltiplo de ATR bajo el mínimo nocturno para el stop (referencia: 0.5)
    "reopen_hour": (6, 10, "int"),       # hora local de la reapertura europea (referencia: 8)
}


def _session_ids(hour_series):
    """Cada barra de las 17:00 (cierre del contado alemán) abre una nueva
    'sesión' que agrupa la ventana nocturna sin liquidez y la sesión europea
    siguiente hasta el próximo cierre de las 17:00. Es un cumsum causal:
    solo usa la hora de la propia barra y de las anteriores."""
    is_close17 = (hour_series == 17)
    return is_close17.cumsum(), is_close17


def indicators(df, atr_period, k, stop_mult, reopen_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour = pd.Series(df.index.hour, index=df.index)
    session_id, is_close17 = _session_ids(hour)
    reopen_mask = (hour == reopen_hour)

    # --- True Range / ATR horario (causal, rolling hacia atrás) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    # ATR expresado como fracción del precio, para que sea comparable en
    # magnitud con el desplazamiento logarítmico (mismo tipo de unidad).
    atr_pct = atr / close

    # --- Cierre de las 17:00 (contado alemán), propagado hacia adelante ---
    close17_series = close.where(is_close17)
    prev_close_17 = close17_series.ffill()

    # --- Desplazamiento nocturno normalizado ---
    disp = np.log(close) - np.log(prev_close_17)
    z = disp / atr_pct.replace(0.0, np.nan)
    # Valor conocido en la barra anterior a la reapertura (última barra de
    # la ventana sin liquidez); es lo que se evalúa al llegar la barra de
    # reapertura, sin usar información de esa barra todavía.
    z_prev = z.shift(1)

    # --- Mínimo de la ventana nocturna (excluye la propia barra de 17:00) ---
    low_masked = low.where(~is_close17)

    def _expanding_min(s):
        return s.expanding(min_periods=1).min()

    overnight_low = low_masked.groupby(session_id, group_keys=False).apply(_expanding_min)
    # Mínimo acumulado hasta la barra anterior (no incluye la barra actual).
    overnight_low_prev = overnight_low.shift(1)

    # --- Referencias "fijadas" en la barra de reapertura y propagadas
    #     durante el resto de la sesión (para el stop intradía) ---
    overnight_low_at_reopen = overnight_low_prev.where(reopen_mask)
    overnight_low_locked = overnight_low_at_reopen.groupby(session_id).ffill()

    atr_prev = atr.shift(1)
    atr_at_reopen = atr_prev.where(reopen_mask)
    atr_locked = atr_at_reopen.groupby(session_id).ffill()

    stop_level = overnight_low_locked - stop_mult * atr_locked

    out = pd.DataFrame(
        {
            "hour": hour,
            "tr": tr,
            "atr": atr,
            "atr_pct": atr_pct,
            "prev_close_17": prev_close_17,
            "disp": disp,
            "z": z,
            "z_prev": z_prev,
            "overnight_low": overnight_low,
            "overnight_low_prev": overnight_low_prev,
            "overnight_low_locked": overnight_low_locked,
            "atr_locked": atr_locked,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, k, stop_mult, reopen_hour):
    ind = indicators(df, atr_period, k, stop_mult, reopen_hour)
    close = df["close"]
    hour = ind["hour"]
    is_close17 = (hour == 17)
    reopen_mask = (hour == reopen_hour)

    # Entrada: en la barra de reapertura europea, si el desplazamiento
    # nocturno normalizado fue suficientemente negativo (venta sin flujo
    # local) y el cierre de esta barra ya no perfora el mínimo de la
    # ventana nocturna (la venta se agotó).
    entries = (
        reopen_mask
        & (ind["z_prev"] < -k)
        & (close >= ind["overnight_low_prev"])
    )
    entries = entries.fillna(False).astype(bool)

    # Salidas:
    #   1) el precio recupera el cierre de las 17:00 del día anterior
    #      (el desplazamiento nocturno queda deshecho)
    #   2) cierre de la barra de las 17:00 del mismo día (nunca se cruza
    #      otra ventana sin liquidez con posición abierta)
    #   3) stop: el precio cae por debajo del mínimo nocturno menos
    #      stop_mult * ATR (la caída no era ruido nocturno)
    exit_recover = close >= ind["prev_close_17"]
    exit_close17 = is_close17
    exit_stop = close < ind["stop_level"]

    exits = exit_recover | exit_close17 | exit_stop
    exits = exits.fillna(False).astype(bool)

    return entries, exits