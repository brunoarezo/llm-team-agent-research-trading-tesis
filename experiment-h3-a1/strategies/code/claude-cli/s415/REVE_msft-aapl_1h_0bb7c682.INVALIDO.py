import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vent_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "n_barras_mov": (2, 12, "int"),
    "salida_frac": (0.1, 0.8, "float"),
    "hold_bars": (3, 15, "int"),
}

# Offset fijo (no es parámetro libre) que define cuánto debe ampliarse el
# z-score más allá de umbral_z para considerar la divergencia "informativa"
# y cortar la posición (regla de salida c). Queda anclado a umbral_z, así
# que se mueve junto con él y no es un parámetro de tamaño ni de filtro extra.
_STOP_ADD = 1.25


def _common_frames(df_a, df_b):
    common_idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[common_idx]
    b = df_b.loc[common_idx]
    return a, b, common_idx


def _first_bar_flags(idx):
    # Causal: compara la fecha de la barra actual con la de la barra
    # inmediatamente anterior (solo pasado).
    dates = pd.Series(idx.date, index=idx)
    is_first = dates != dates.shift(1)
    is_first.iloc[0] = True
    return is_first


def _last_bar_flags(idx):
    # Estructural: usa el horario de la barra (hora:minuto) dentro de su
    # propia fecha para saber si es la última barra programada de la sesión.
    # No usa ningún valor de precio futuro, solo el calendario de sesión.
    minute_key = idx.hour * 60 + idx.minute
    s = pd.Series(minute_key, index=idx)
    max_per_day = s.groupby(idx.date).transform("max")
    return s == max_per_day


def indicators(df_a, df_b, vent_z, umbral_z, n_barras_mov, salida_frac, hold_bars):
    a, b, common_idx = _common_frames(df_a, df_b)

    s = np.log(a["close"]) - np.log(b["close"])

    roll_mean = s.rolling(vent_z).mean().shift(1)
    roll_std = s.rolling(vent_z).std().shift(1)
    z = (s - roll_mean) / roll_std

    z_prev_mov = z.shift(n_barras_mov)

    first_a = _first_bar_flags(common_idx)
    first_b = _first_bar_flags(common_idx)  # mismas barras comunes -> misma fecha
    is_first_bar = first_a | first_b
    is_last_bar = _last_bar_flags(common_idx)

    out = pd.DataFrame(
        {
            "s": s,
            "z": z,
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "z_prev_mov": z_prev_mov,
            "is_first_bar": is_first_bar,
            "is_last_bar": is_last_bar,
        },
        index=common_idx,
    )

    out = out.reindex(df_a.index)
    out["is_first_bar"] = out["is_first_bar"].fillna(False)
    out["is_last_bar"] = out["is_last_bar"].fillna(False)
    return out


def generate_signals(df_a, df_b, vent_z, umbral_z, n_barras_mov, salida_frac, hold_bars):
    ind = indicators(df_a, df_b, vent_z, umbral_z, n_barras_mov, salida_frac, hold_bars)

    z = ind["z"]
    z_prev_mov = ind["z_prev_mov"]
    is_first_bar = ind["is_first_bar"]
    is_last_bar = ind["is_last_bar"]

    valid = z.notna() & z_prev_mov.notna()

    # --- Entrada largo spread (comprar A=msft, vender B=aapl): spread barato ---
    cond_barato = z < -umbral_z
    cond_abrupto = z_prev_mov > (-umbral_z / 2.0)
    cond_no_apertura = ~is_first_bar

    entradas_largo = (valid & cond_barato & cond_abrupto & cond_no_apertura).fillna(False)

    # La idea solo opera el lado largo del spread.
    entradas_corto = pd.Series(False, index=ind.index)

    # --- Salidas largo ---
    cond_reversion = z >= (-umbral_z * salida_frac)
    cond_stop = z < (-umbral_z - _STOP_ADD)
    cond_fin_sesion = is_last_bar

    # bars_since_entry: conteo causal de barras desde la última entrada,
    # calculado con forward-fill (solo usa información pasada).
    idx_pos = np.arange(len(ind))
    entry_mask = entradas_largo.to_numpy()
    entry_positions = np.where(entry_mask, idx_pos, np.nan)
    entry_positions_s = pd.Series(entry_positions, index=ind.index).ffill()
    bars_since_entry = idx_pos - entry_positions_s.to_numpy()
    tiene_entrada_previa = entry_positions_s.notna().to_numpy()
    cond_hold = pd.Series(
        tiene_entrada_previa & (bars_since_entry >= hold_bars), index=ind.index
    )

    salidas_largo = (
        valid.fillna(False)
        & (cond_reversion.fillna(False) | cond_stop.fillna(False) | cond_hold | cond_fin_sesion)
    )
    # Exclusividad: una entrada no puede ser simultáneamente una salida.
    salidas_largo = salidas_largo & ~entradas_largo

    salidas_corto = pd.Series(False, index=ind.index)

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto