import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slot_entrada": (0, 47, "int"),     # slot de 30 min del día (0=00:00-00:30 ... 47=23:30-24:00)
    "ret_n": (2, 20, "int"),            # barras de retorno reciente usadas como filtro
    "umbral": (0.05, 2.0, "float"),     # umbral (%) de caída máxima admitida antes de comprar
    "hold_bars": (1, 12, "int"),        # barras de mantenimiento normal de la posición
    "gap_slots": (4, 24, "int"),        # slots hasta el arranque de Londres (cierre forzado)
}

_DOW_CENTRAL = (1, 2, 3)  # martes, miércoles, jueves (lunes=0)


def _slot_of_day(index):
    # slot de 30 minutos dentro del día: 0..47
    return (index.hour.astype(int) * 2 + (index.minute.astype(int) // 30))


def indicators(df, slot_entrada, ret_n, umbral, hold_bars, gap_slots):
    out = pd.DataFrame(index=df.index)

    close = df["close"]

    # Momento reciente (retorno de las ultimas ret_n barras completadas, sin usar futuro)
    out["ret_mom_pct"] = close.pct_change(ret_n) * 100.0

    # Ubicación temporal de cada barra
    out["dow"] = df.index.dayofweek.astype(int)
    out["slot"] = _slot_of_day(df.index).astype(int)

    # Slot objetivo de entrada (constante, expuesto para depuración)
    out["slot_entrada_cfg"] = slot_entrada

    # Duración efectiva de mantenimiento, acotada por el hueco hasta Londres
    hold_efectivo = min(hold_bars, gap_slots)
    out["hold_efectivo"] = hold_efectivo

    # Slot en el que se fuerza el cierre (arranque de Londres)
    slot_limite = (slot_entrada + gap_slots) % 48
    out["slot_limite"] = slot_limite

    # Máscaras auxiliares como valores continuos (0/1)
    out["es_dia_central"] = out["dow"].isin(_DOW_CENTRAL).astype(int)
    out["umbral_cfg"] = umbral

    return out


def generate_signals(df, slot_entrada, ret_n, umbral, hold_bars, gap_slots):
    ind = indicators(df, slot_entrada, ret_n, umbral, hold_bars, gap_slots)

    dow = ind["dow"]
    slot = ind["slot"]
    ret_mom = ind["ret_mom_pct"]

    es_dia_central = dow.isin(_DOW_CENTRAL)
    es_slot_entrada = slot == slot_entrada
    no_huida_yen = ret_mom > -umbral  # no comprar en plena huida hacia el yen

    entries = (es_dia_central & es_slot_entrada & no_huida_yen).fillna(False)

    hold_efectivo = min(hold_bars, gap_slots)
    slot_limite = (slot_entrada + gap_slots) % 48

    # Salida por tiempo: hold_efectivo barras después de cada entrada (sin lookahead,
    # ya que shift positivo solo mira hacia atrás en el tiempo).
    salida_por_tiempo = entries.shift(hold_efectivo, fill_value=False)

    # Salida forzada: antes del arranque de la sesión de Londres.
    salida_forzada = slot == slot_limite

    exits = (salida_por_tiempo | salida_forzada).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits