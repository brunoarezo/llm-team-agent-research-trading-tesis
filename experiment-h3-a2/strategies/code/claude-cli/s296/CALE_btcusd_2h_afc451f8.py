import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 22, "int"),   # hora del día (se ajusta a rejilla de 2h) en la que se entra el domingo
    "hora_ref": (0, 22, "int"),       # hora del cierre de referencia del viernes (se ajusta a rejilla de 2h)
    "ret_thr": (0.001, 0.05, "float"),  # umbral mínimo de caída acumulada desde el cierre del viernes
    "hold_bars": (1, 15, "int"),      # barras (de 2h) que se mantiene la posición tras entrar
}


def _snap_hour(h):
    # Ajusta cualquier hora entera a la rejilla de barras de 2h (0,2,4,...,22)
    h = int(round(h / 2.0) * 2) % 24
    return h


def indicators(df, hora_entrada, hora_ref, ret_thr, hold_bars):
    entrada_h = _snap_hour(hora_entrada)
    ref_h = _snap_hour(hora_ref)

    idx = df.index
    weekday = idx.weekday  # Lunes=0 ... Domingo=6
    hour = idx.hour

    # Cierre del viernes en la hora de referencia (snapshot semanal)
    mask_ref = (weekday == 4) & (hour == ref_h)
    ref_close_raw = df["close"].where(mask_ref)
    # Se propaga hacia adelante SOLO con información ya conocida (el viernes es
    # anterior en el tiempo al resto de la semana siguiente), nunca hacia atrás.
    ref_close = ref_close_raw.ffill()

    weekend_ret = (df["close"] - ref_close) / ref_close

    out = pd.DataFrame(index=df.index)
    out["ref_close"] = ref_close
    out["weekend_ret"] = weekend_ret
    out["is_sunday_entry_hour"] = ((weekday == 6) & (hour == entrada_h)).astype(int)
    return out


def generate_signals(df, hora_entrada, hora_ref, ret_thr, hold_bars):
    ind = indicators(df, hora_entrada, hora_ref, ret_thr, hold_bars)

    is_target_bar = ind["is_sunday_entry_hour"] == 1
    weakness = ind["weekend_ret"] < -ret_thr

    entries = (is_target_bar & weakness).fillna(False)
    entries = entries.reindex(df.index, fill_value=False)

    # Salida causal: hold_bars barras después de cada entrada (desplazamiento
    # hacia adelante en el tiempo a partir de un evento ya ocurrido, no lookahead).
    exits = entries.shift(hold_bars, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits