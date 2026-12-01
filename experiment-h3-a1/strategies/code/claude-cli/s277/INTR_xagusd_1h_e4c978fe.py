import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (0, 5, "int"),       # hora UTC de inicio de la ventana asiática
    "hora_entrada": (6, 11, "int"),     # hora UTC de la apertura de Londres (entrada)
    "umbral_ret": (0.5, 3.0, "float"),  # umbral en desviaciones típicas
    "ventana_sesiones": (20, 90, "int"),  # nº de sesiones previas para la std
    "hold_bars": (1, 10, "int"),        # barras en posición
}


def _compute_core(df, hora_inicio, hora_entrada, ventana_sesiones):
    """Calcula, sin usar información futura, el retorno de la ventana
    asiática ya cerrada y su z-score frente a sesiones previas."""

    session = df.index.normalize()

    # --- open de referencia de la ventana asiática -------------------
    # Solo se marca en la barra de hora_inicio; se propaga hacia adelante
    # DENTRO del mismo día (ffill por grupo), nunca hacia atrás.
    mask_open = df.index.hour == hora_inicio
    open_at_start = df["open"].where(mask_open)
    asian_open = open_at_start.groupby(session).ffill()

    # --- cierre de la última barra asiática (ya cerrada) --------------
    # shift(1) usa exclusivamente la barra anterior (pasado), nunca el
    # cierre de la barra actual ni de barras futuras.
    prev_close = df["close"].shift(1)

    mask_entry_hour = df.index.hour == hora_entrada
    raw_window_ret = (prev_close - asian_open) / asian_open
    asian_window_ret = raw_window_ret.where(mask_entry_hour)

    # se propaga hacia adelante DENTRO del mismo día a partir de la hora
    # de entrada: para horas posteriores el dato ya es pasado conocido;
    # para horas anteriores a hora_entrada permanece NaN (aún no existe).
    asian_window_ret_full = asian_window_ret.groupby(session).ffill()

    # --- serie de un valor por sesión (día) ---------------------------
    ret_by_session = asian_window_ret.groupby(session).first()

    min_periods = int(max(10, ventana_sesiones // 2))
    rolling_std_by_session = ret_by_session.rolling(
        window=ventana_sesiones, min_periods=min_periods
    ).std()

    # se excluye la sesión actual: solo sesiones estrictamente previas.
    rolling_std_prev = rolling_std_by_session.shift(1)

    # se traslada el valor diario (conocido de antemano, calculado solo
    # con sesiones pasadas) a todas las barras de ese día.
    z_std = pd.Series(session, index=df.index).map(rolling_std_prev)

    z_score = asian_window_ret_full / z_std

    return asian_window_ret_full, z_std, z_score, mask_entry_hour


def indicators(df, hora_inicio, hora_entrada, umbral_ret, ventana_sesiones, hold_bars):
    asian_window_ret, z_std, z_score, _ = _compute_core(
        df, hora_inicio, hora_entrada, ventana_sesiones
    )

    out = pd.DataFrame(index=df.index)
    out["asian_window_ret"] = asian_window_ret
    out["z_std"] = z_std
    out["z_score"] = z_score
    return out


def generate_signals(df, hora_inicio, hora_entrada, umbral_ret, ventana_sesiones, hold_bars):
    asian_window_ret, z_std, z_score, mask_entry_hour = _compute_core(
        df, hora_inicio, hora_entrada, ventana_sesiones
    )

    condicion = (z_score < -umbral_ret) & z_std.notna() & asian_window_ret.notna()
    entries = (mask_entry_hour & condicion).fillna(False).astype(bool)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits