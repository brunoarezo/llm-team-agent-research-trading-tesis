import pandas as pd
import numpy as np

# -----------------------------------------------------------------------
# IDEA: Continuación nocturna del desequilibrio overnight en el DAX antes
# de la apertura de EE. UU. Se opera solo en largo. La "referencia" de
# cada día es el cierre de la última barra ANTES de las 15:30 CET; el
# desplazamiento previo compara esa referencia con el cierre de sesión
# del día hábil anterior. La entrada ocurre en la primera barra que
# arranca a partir de las 15:30 CET si ese desplazamiento (normalizado
# por su propia volatilidad histórica, calculada solo con días pasados)
# supera un umbral y el precio no se ha revertido ya al arrancar la
# ventana de solapamiento.
# -----------------------------------------------------------------------

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),      # ventana (en días) para normalizar el desplazamiento
    "z_in": (0.2, 2.0, "float"),   # umbral de desplazamiento normalizado para entrar
    "hold_bars": (2, 10, "int"),   # nº máximo de barras de 30min en posición
}

_CUTOFF_MIN = 15 * 60 + 30  # 15:30 CET en minutos desde medianoche


def _session_masks(idx):
    minutes = idx.hour * 60 + idx.minute
    mask_pre = minutes < _CUTOFF_MIN   # barras antes de las 15:30 (sesión europea "pura")
    mask_at = ~mask_pre                # barras a partir de las 15:30 (ventana de solapamiento)
    return mask_pre, mask_at


def _daily_frame(df, vol_n):
    idx = df.index
    day = idx.normalize()
    mask_pre, mask_at = _session_masks(idx)

    # Cierre de referencia: última barra cerrada antes de las 15:30, por día.
    ref_close = df["close"][mask_pre].groupby(day[mask_pre]).last()

    # Cierre de sesión completo (última barra del día hábil), por día.
    session_close = df["close"].groupby(day).last()

    # Cierre de sesión del día hábil anterior (shift posicional, sin freq).
    prev_close = session_close.shift(1)

    # Desplazamiento previo (overnight->apertura US) respecto al cierre anterior.
    disp = ref_close / prev_close - 1.0

    # Volatilidad del desplazamiento usando SOLO días pasados (se excluye el
    # propio día para no normalizar con información contemporánea propia).
    disp_std_prev = disp.shift(1).rolling(vol_n, min_periods=vol_n).std()
    disp_z = disp / disp_std_prev

    daily = pd.DataFrame({
        "ref_close": ref_close,
        "session_close": session_close,
        "disp": disp,
        "disp_z": disp_z,
    })
    return daily, day, mask_pre, mask_at


def indicators(df, vol_n, z_in, hold_bars):
    daily, day, mask_pre, mask_at = _daily_frame(df, vol_n)
    idx = df.index
    day_s = pd.Series(day, index=idx)

    ref_close_bar = day_s.map(daily["ref_close"])
    disp_bar = day_s.map(daily["disp"])
    disp_z_bar = day_s.map(daily["disp_z"])

    # Estos valores solo se conocen efectivamente a partir de las 15:30 de
    # cada día (antes de eso la referencia del propio día aún no existe).
    ref_close_s = pd.Series(np.nan, index=idx)
    disp_s = pd.Series(np.nan, index=idx)
    disp_z_s = pd.Series(np.nan, index=idx)

    ref_close_s[mask_at] = ref_close_bar[mask_at]
    disp_s[mask_at] = disp_bar[mask_at]
    disp_z_s[mask_at] = disp_z_bar[mask_at]

    out = pd.DataFrame({
        "ref_close": ref_close_s,
        "displacement": disp_s,
        "displacement_z": disp_z_s,
    }, index=idx)
    return out


def generate_signals(df, vol_n, z_in, hold_bars):
    daily, day, mask_pre, mask_at = _daily_frame(df, vol_n)
    idx = df.index
    day_s = pd.Series(day, index=idx)

    ref_close_bar = day_s.map(daily["ref_close"])
    disp_z_bar = day_s.map(daily["disp_z"])
    close = df["close"]

    # Primera barra de cada día que arranca a partir de las 15:30 CET.
    at_day = day_s[mask_at]
    at_cumcount = at_day.groupby(at_day).cumcount()
    is_first_at = pd.Series(False, index=idx)
    is_first_at.loc[at_day.index[at_cumcount == 0]] = True

    cond_a = disp_z_bar > z_in                 # desplazamiento no trivial al alza
    cond_b = close > ref_close_bar              # no se ha revertido al arrancar

    entries = (mask_at & is_first_at & cond_a & cond_b).fillna(False).astype(bool)

    # Posición (0-indexada) de cada barra dentro de su día, y última barra del día.
    bar_pos = df.groupby(day_s).cumcount()
    last_pos_of_day = bar_pos.groupby(day_s).transform("max")

    entry_pos_by_day = bar_pos[entries].groupby(day_s[entries]).first()
    entry_pos_bar = day_s.map(entry_pos_by_day)
    has_entry_day = entry_pos_bar.notna()

    bars_since_entry = bar_pos - entry_pos_bar
    after_entry = has_entry_day & (bars_since_entry > 0)

    exit_hold = after_entry & (bars_since_entry >= hold_bars)          # (c) tiempo máximo
    exit_break = after_entry & (close < ref_close_bar)                 # (b) desplazamiento anulado
    exit_eod = after_entry & (bar_pos == last_pos_of_day)              # (a) fin de sesión, sin overnight

    exits = (exit_hold | exit_break | exit_eod).fillna(False).astype(bool)

    return entries, exits