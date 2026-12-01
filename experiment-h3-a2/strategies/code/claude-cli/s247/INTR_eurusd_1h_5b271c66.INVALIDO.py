import pandas as pd
import numpy as np

# Parámetros libres: cada uno mueve entradas (entry_hour, ret_min, mult_v)
# o salidas (hold_bars, k_atr).
PARAM_SPACE = {
    "entry_hour": (12, 22, "int"),     # hora (servidor) del viernes en la que se evalúa la entrada
    "ret_min": (0.001, 0.02, "float"), # caída mínima semanal (fracción) exigida para considerar inventario corto
    "mult_v": (0.3, 1.3, "float"),     # umbral de iliquidez: volumen reciente vs. histórico del mismo tramo
    "hold_bars": (1, 12, "int"),       # barras 1h que se mantiene la posición como máximo
    "k_atr": (0.5, 3.0, "float"),      # múltiplo de ATR(14) para el stop
}

_ULT_N_SEMANAS = 8  # ventana fija (no es parámetro libre) para el histórico del mismo tramo horario


def _week_id(idx):
    iso = idx.to_series().dt.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def indicators(df, entry_hour, ret_min, mult_v, hold_bars, k_atr):
    idx = df.index
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    dow = pd.Series(idx.dayofweek, index=idx)   # lunes=0 ... viernes=4, domingo=6
    hour = pd.Series(idx.hour, index=idx)

    # --- retorno semanal desde el cierre del lunes (solo pasado dentro de la semana) ---
    week_id = _week_id(idx)
    monday_close = close.groupby(week_id).transform("first")
    week_return = (close - monday_close) / monday_close

    # --- confirmación de iliquidez: volumen medio de las últimas 3 barras cerradas ---
    vol3_avg = volume.rolling(3, min_periods=3).mean()

    # media histórica del mismo tramo (mismo día de semana + misma hora) en semanas previas,
    # usando solo observaciones ya cerradas (shift(1) dentro del grupo antes de promediar)
    slot = dow * 100 + hour
    hist_avg_vol_slot = volume.groupby(slot).transform(
        lambda s: s.shift(1).rolling(_ULT_N_SEMANAS, min_periods=1).mean()
    )

    # --- ATR(14) causal para el stop ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=idx)
    out["week_return"] = week_return
    out["vol3_avg"] = vol3_avg
    out["hist_avg_vol_slot"] = hist_avg_vol_slot
    out["atr"] = atr
    out["stop_distance"] = k_atr * atr
    out["is_friday_entry_hour"] = ((dow == 4) & (hour == entry_hour)).astype(int)
    return out


def generate_signals(df, entry_hour, ret_min, mult_v, hold_bars, k_atr):
    ind = indicators(df, entry_hour, ret_min, mult_v, hold_bars, k_atr)
    idx = df.index
    close = df["close"]

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    week_return = ind["week_return"]
    vol3_avg = ind["vol3_avg"]
    hist_avg_vol_slot = ind["hist_avg_vol_slot"]
    atr = ind["atr"]

    candidate = (
        (dow == 4)
        & (hour == entry_hour)
        & (week_return < -ret_min)
        & hist_avg_vol_slot.notna()
        & (hist_avg_vol_slot > 0)
        & (vol3_avg < mult_v * hist_avg_vol_slot)
        & atr.notna()
    )
    candidate = candidate.fillna(False)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    n = len(idx)
    close_vals = close.values
    atr_vals = atr.values
    candidate_positions = np.flatnonzero(candidate.values)

    block_until = -1
    for pos in candidate_positions:
        if pos <= block_until:
            continue  # ya hay una posición abierta, no se solapan entradas

        entry_price = close_vals[pos]
        entries.iloc[pos] = True

        end_scan = min(pos + hold_bars, n - 1)
        stop_pos = None
        for j in range(pos + 1, end_scan + 1):
            a = atr_vals[j]
            if not np.isnan(a) and close_vals[j] < entry_price - k_atr * a:
                stop_pos = j
                break

        exit_pos = stop_pos if stop_pos is not None else end_scan
        exits.iloc[exit_pos] = True
        block_until = exit_pos

    return entries, exits