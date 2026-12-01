import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d_sesiones": (10, 60, "int"),
    "z_in": (1.0, 3.5, "float"),
    "vol_mult": (0.8, 2.5, "float"),
    "f_reversion": (0.3, 1.0, "float"),
    "h_barras": (3, 20, "int"),
}


def _slot_of_day(index, bars_per_day=48):
    minutes = index.hour * 60 + index.minute
    slot = (minutes // 30).astype(int)
    return slot


def indicators(df, d_sesiones, z_in, vol_mult, f_reversion, h_barras):
    close = df["close"]
    volume = df["volume"]

    log_close = np.log(close)
    r = log_close.diff()

    slot = _slot_of_day(df.index)
    slot_s = pd.Series(slot, index=df.index)

    # Ventana de barras equivalente a d_sesiones sesiones de 48 slots/dia,
    # calculada por slot (cada slot ocurre una vez por sesion).
    window = d_sesiones

    r_by_slot = pd.DataFrame({"r": r, "slot": slot_s})
    vol_slot = r_by_slot.groupby("slot")["r"].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=max(5, window // 3)).std()
    )

    vol_by_slot = pd.DataFrame({"v": volume, "slot": slot_s})
    vol_mean_slot = vol_by_slot.groupby("slot")["v"].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=max(5, window // 3)).mean()
    )

    vol_slot = vol_slot.replace(0, np.nan)
    e = r / vol_slot

    vol_ratio = volume / vol_mean_slot

    out = pd.DataFrame(index=df.index)
    out["log_return"] = r
    out["vol_slot"] = vol_slot
    out["exceso_normalizado"] = e
    out["volumen_medio_slot"] = vol_mean_slot
    out["ratio_volumen"] = vol_ratio
    return out


def generate_signals(df, d_sesiones, z_in, vol_mult, f_reversion, h_barras):
    close = df["close"]
    ind = indicators(df, d_sesiones, z_in, vol_mult, f_reversion, h_barras)

    e = ind["exceso_normalizado"]
    vol_slot = ind["vol_slot"]
    ratio_volumen = ind["ratio_volumen"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = e.notna() & vol_slot.notna() & ratio_volumen.notna()

    # Solo lado largo: exceso hacia abajo (r fuertemente negativo respecto a su
    # slot horario) con volumen confirmado -> se espera reversion al alza.
    long_condition = valid & (e < -z_in) & (ratio_volumen > vol_mult)

    close_vals = close.values
    vol_slot_vals = vol_slot.values
    long_cond_vals = long_condition.values

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    prev_close_at_entry = np.nan  # close[-1] previo a la barra excesiva
    vol_slot_at_entry = np.nan

    i = 1
    while i < n:
        if not in_position:
            if long_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_close = close_vals[i]
                prev_close_at_entry = close_vals[i - 1]
                vol_slot_at_entry = vol_slot_vals[i]
        else:
            bars_since_entry = i - entry_idx
            desplazamiento = prev_close_at_entry - entry_close  # objetivo de recuperacion (positivo si fue caida)

            exit_now = False

            if desplazamiento > 0 and not np.isnan(vol_slot_at_entry):
                objetivo = entry_close + f_reversion * desplazamiento
                if close_vals[i] >= objetivo:
                    exit_now = True

                # Corte de perdidas: extension adicional en la direccion original
                stop_level = entry_close - m_stop(vol_slot_at_entry) if False else None

            if bars_since_entry >= h_barras:
                exit_now = True

            if not np.isnan(vol_slot_at_entry):
                stop_price = entry_close * np.exp(-1.5 * vol_slot_at_entry)
                if close_vals[i] <= stop_price:
                    exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_close = np.nan
                prev_close_at_entry = np.nan
                vol_slot_at_entry = np.nan

        i += 1

    return entries, exits


def m_stop(vol_slot_at_entry):
    return 1.5 * vol_slot_at_entry