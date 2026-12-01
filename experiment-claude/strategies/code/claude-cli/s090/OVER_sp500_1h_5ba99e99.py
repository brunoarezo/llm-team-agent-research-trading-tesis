import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (7, 11, "int"),          # hora (bar) de apertura de la sesión de contado americana
    "hora_cierre_entrada": (13, 17, "int"),   # hora (bar) de la última barra completa antes del cierre
    "hora_salida": (7, 11, "int"),            # hora (bar) de la reapertura del contado al día siguiente
    "umbral_cierre": (0.4, 0.9, "float"),     # umbral de (close-low)/(high-low)
    "hold_bars_max": (5, 40, "int"),          # tope de barras en posición si no aparece la hora de salida
}


def _session_fields(df, hora_apertura, hora_cierre_entrada):
    """Construye, solo con información pasada o presente, los campos de sesión."""
    hour = pd.Series(df.index.hour, index=df.index)
    date = df.index.normalize()

    is_open_bar = (hour == hora_apertura)
    is_entry_bar = (hour == hora_cierre_entrada)

    # Referencia de apertura de la sesión de contado: se marca únicamente en la
    # barra de apertura y se propaga HACIA ADELANTE (ffill) dentro del mismo
    # día calendario. ffill solo copia valores de barras anteriores (o la
    # propia) hacia barras posteriores: nunca usa información futura.
    open_marked = df["open"].where(is_open_bar.values)
    day_open_ref = open_marked.groupby(date).transform(lambda s: s.ffill())

    # Retorno de la sesión en curso hasta la barra actual (ambas puntas ya
    # cerradas en el momento de evaluarlo).
    session_return = df["close"] / day_open_ref - 1.0

    rng = df["high"] - df["low"]
    range_pos = (df["close"] - df["low"]) / rng.replace(0.0, np.nan)

    return is_open_bar, is_entry_bar, day_open_ref, session_return, range_pos


def indicators(df, hora_apertura, hora_cierre_entrada, hora_salida, umbral_cierre, hold_bars_max):
    is_open_bar, is_entry_bar, day_open_ref, session_return, range_pos = _session_fields(
        df, hora_apertura, hora_cierre_entrada
    )
    hour = pd.Series(df.index.hour, index=df.index)
    is_exit_hour = (hour == hora_salida)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour.astype(float)
    out["is_open_bar"] = is_open_bar.astype(float)
    out["is_entry_hour"] = is_entry_bar.astype(float)
    out["is_exit_hour"] = is_exit_hour.astype(float)
    out["day_open_ref"] = day_open_ref
    out["session_return"] = session_return
    out["range_pos"] = range_pos
    return out


def generate_signals(df, hora_apertura, hora_cierre_entrada, hora_salida, umbral_cierre, hold_bars_max):
    is_open_bar, is_entry_bar, day_open_ref, session_return, range_pos = _session_fields(
        df, hora_apertura, hora_cierre_entrada
    )

    entries = (
        is_entry_bar
        & day_open_ref.notna()
        & session_return.gt(0)
        & range_pos.gt(umbral_cierre)
    )
    entries = entries.fillna(False)

    hour = pd.Series(df.index.hour, index=df.index)
    exits_time = (hour == hora_salida)

    # Salvaguarda: si la hora de reapertura no llega a tiempo (huecos de
    # datos, feriados, fin de semana largo), se fuerza la salida tras
    # hold_bars_max barras desde la entrada. Se calcula con cumsum/cumcount,
    # que solo acumulan información hasta la fila actual (nunca futura).
    entry_group = entries.cumsum()
    bars_since_entry = df.groupby(entry_group).cumcount()
    exits_forced = (bars_since_entry >= hold_bars_max) & (entry_group > 0)

    exits = (exits_time | exits_forced).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits