import numpy as np
import pandas as pd

PARAM_SPACE = {
    "h": (0.2, 1.4, "float"),          # umbral de gap en múltiplos de su desviación típica
    "pos_thresh": (0.1, 0.7, "float"), # posición mínima del cierre de la barra de apertura dentro de su rango
    "atr_period": (15, 65, "int"),     # periodo del ATR para el stop
    "atr_mult": (0.4, 2.0, "float"),   # múltiplo de ATR para el stop
    "std_window": (20, 100, "int"),    # nº de sesiones para la desviación típica del gap
}


def _session_building_blocks(df, atr_period, std_window):
    """Calcula, de forma causal, los componentes de sesión reutilizados por
    indicators() y generate_signals()."""
    idx = df.index
    dates = pd.Series(idx.date, index=idx)
    # True en la primera barra de cada sesión (día). No usa información futura:
    # solo compara la fecha de la barra actual con la de la barra anterior.
    session_change = dates.ne(dates.shift(1))

    prev_close = df["close"].shift(1)

    # Brecha de apertura, calculada únicamente en la primera barra de sesión.
    gap_raw = (df["open"] - prev_close) / prev_close
    gap_at_open = gap_raw.where(session_change)
    # Se propaga hacia adelante (solo con datos pasados) para poder usarla
    # en la segunda barra y siguientes de la misma sesión.
    gap_ffill = gap_at_open.ffill()

    # Desviación típica del gap usando únicamente sesiones PREVIAS (shift(1)
    # antes del rolling excluye el gap de la sesión actual).
    gap_only = gap_at_open.dropna()
    min_p = max(10, std_window // 4)
    gap_std_only = gap_only.shift(1).rolling(std_window, min_periods=min_p).std()
    gap_std = gap_std_only.reindex(idx).ffill()

    # Cierre previo a la brecha, mantenido durante toda la sesión (para
    # detectar el "cierre del gap").
    prev_close_ref = prev_close.where(session_change).ffill()

    # Posición del cierre de una barra dentro de su propio rango [low, high].
    rng = df["high"] - df["low"]
    pos = (df["close"] - df["low"]) / rng
    pos = pos.replace([np.inf, -np.inf], np.nan)
    pos_prev = pos.shift(1)  # valor de la barra anterior (la de apertura)

    is_second_bar = session_change.shift(1).fillna(False)

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=max(5, atr_period // 4)).mean()

    return {
        "session_change": session_change,
        "gap": gap_ffill,
        "gap_std": gap_std,
        "prev_close_ref": prev_close_ref,
        "pos_prev": pos_prev,
        "is_second_bar": is_second_bar,
        "atr": atr,
    }


def indicators(df, h, pos_thresh, atr_period, atr_mult, std_window):
    blocks = _session_building_blocks(df, atr_period, std_window)

    out = pd.DataFrame(index=df.index)
    out["gap"] = blocks["gap"]
    out["gap_std"] = blocks["gap_std"]
    out["prev_close_ref"] = blocks["prev_close_ref"]
    out["pos_prev"] = blocks["pos_prev"]
    out["atr"] = blocks["atr"]
    out["session_change"] = blocks["session_change"].astype(float)
    out["is_second_bar"] = blocks["is_second_bar"].astype(float)
    return out


def generate_signals(df, h, pos_thresh, atr_period, atr_mult, std_window):
    ind = indicators(df, h, pos_thresh, atr_period, atr_mult, std_window)

    is_second_bar = ind["is_second_bar"] > 0.5
    gap = ind["gap"]
    gap_std = ind["gap_std"]
    pos_prev = ind["pos_prev"]

    entry_cond = (
        is_second_bar
        & (gap < 0)
        & (gap.abs() > (h * gap_std))
        & (pos_prev > pos_thresh)
    )
    entries = entry_cond.fillna(False)

    # Salida 1: el precio recupera el cierre previo a la brecha (cierre del gap).
    exit_gap_closed = df["close"] >= ind["prev_close_ref"]

    # Salida 2: forzar el cierre a más tardar al empezar la siguiente sesión
    # (aproximación causal del "cierre de la sesión de Tokio": no se puede
    # saber cuál es la última barra de la sesión actual sin mirar al futuro,
    # así que se cierra en cuanto arranca la sesión siguiente).
    exit_session_end = ind["session_change"] > 0.5

    # Salida 3: stop de volatilidad basado en ATR respecto al precio de entrada.
    entry_price_ref = df["close"].where(entries).ffill()
    stop_hit = df["close"] < (entry_price_ref - atr_mult * ind["atr"])

    exits = (exit_gap_closed | exit_session_end | stop_hit).fillna(False)

    return entries.astype(bool), exits.astype(bool)