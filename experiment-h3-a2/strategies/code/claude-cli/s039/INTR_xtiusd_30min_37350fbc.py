import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_ref_slot": (0, 47, "int"),
    "hora_entrada_slot": (0, 47, "int"),
    "k_umbral": (0.3, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
    "vol_window": (10, 40, "int"),
}


def _slot_to_hm(slot):
    slot = int(round(slot))
    slot = min(max(slot, 0), 47)
    return slot // 2, (slot % 2) * 30


def indicators(df, hora_ref_slot, hora_entrada_slot, k_umbral, hold_bars, vol_window):
    ref_hour, ref_minute = _slot_to_hm(hora_ref_slot)
    ent_hour, ent_minute = _slot_to_hm(hora_entrada_slot)

    idx_hour = df.index.hour
    idx_minute = df.index.minute

    is_ref_bar = (idx_hour == ref_hour) & (idx_minute == ref_minute)
    is_entry_bar = (idx_hour == ent_hour) & (idx_minute == ent_minute)

    # Cierre de referencia: solo toma valor en la barra hora_ref y se
    # propaga EXCLUSIVAMENTE hacia adelante (ffill). Nunca se usa bfill,
    # por lo que en cada fila solo refleja información ya conocida
    # (el propio cierre de esa barra o uno anterior).
    ref_close = df["close"].where(is_ref_bar).ffill()

    # Cierre de la última barra ya cerrada antes de la barra de entrada
    # (una barra hacia atrás), nunca la propia barra de entrada.
    prev_close = df["close"].shift(1)

    overnight_return = (prev_close - ref_close) / ref_close

    # Desviación típica de los retornos nocturnos de sesiones PASADAS.
    # Se aísla una observación por sesión (solo en las barras de entrada,
    # en orden cronológico) y se desplaza una posición (shift(1)) para
    # que el umbral de la sesión actual solo use sesiones anteriores.
    entry_idx = df.index[is_entry_bar]
    overnight_at_entry = overnight_return.reindex(entry_idx)
    rolling_std_sessions = (
        overnight_at_entry.rolling(window=vol_window, min_periods=vol_window)
        .std()
        .shift(1)
    )
    umbral_std = rolling_std_sessions.reindex(df.index)

    bar_range = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ref_close"] = ref_close
    out["overnight_return"] = overnight_return
    out["umbral_std"] = umbral_std
    out["close_pos"] = close_pos
    out["is_entry_bar"] = is_entry_bar.astype(float)
    return out


def generate_signals(df, hora_ref_slot, hora_entrada_slot, k_umbral, hold_bars, vol_window):
    ind = indicators(df, hora_ref_slot, hora_entrada_slot, k_umbral, hold_bars, vol_window)

    is_entry_bar = ind["is_entry_bar"] > 0.5
    overnight_return = ind["overnight_return"]
    umbral_std = ind["umbral_std"]
    close_pos = ind["close_pos"]
    ref_close = ind["ref_close"]

    entries = (
        is_entry_bar
        & overnight_return.notna()
        & umbral_std.notna()
        & (overnight_return < 0)
        & (overnight_return.abs() > (k_umbral * umbral_std))
        & close_pos.notna()
        & (close_pos > 0.5)
    ).fillna(False)

    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].to_numpy()
    ref_vals = ref_close.to_numpy()
    n = len(df)
    hold = int(hold_bars)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = []
    for pos in entry_positions:
        target = ref_vals[pos]
        end_pos = min(pos + hold, n - 1)
        exit_pos = end_pos
        if pos + 1 <= end_pos and not np.isnan(target):
            for j in range(pos + 1, end_pos + 1):
                if close_vals[j] >= target:
                    exit_pos = j
                    break
        exit_positions.append(exit_pos)

    if exit_positions:
        exits.iloc[exit_positions] = True

    return entries, exits