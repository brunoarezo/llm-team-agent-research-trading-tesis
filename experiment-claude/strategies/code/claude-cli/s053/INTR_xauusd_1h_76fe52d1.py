import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_solape": (10, 18, "int"),   # hora (índice) de la barra de solape Londres-NY
    "mult": (1.0, 3.0, "float"),      # múltiplo de la mediana de volumen/tics exigido en la barra previa
    "vent": (5, 60, "int"),           # nº de sesiones pasadas (misma hora) para la mediana de volumen
    "umbral_pos": (0.15, 0.5, "float"),  # techo de (close-low)/(high-low) para considerar cierre "débil"
    "hold": (1, 10, "int"),           # barras máximas en posición tras la entrada
}


def indicators(df, hora_solape, mult, vent, umbral_pos, hold):
    hour = df.index.hour

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / rng

    min_p = max(3, vent // 3)

    # Mediana de volumen para cada hora del día, usando solo ocurrencias PASADAS
    # de esa misma hora (shift(1) antes del rolling evita usar la barra actual).
    med_vol = pd.Series(np.nan, index=df.index)
    for h in range(24):
        mask = hour == h
        if not mask.any():
            continue
        vol_h = df.loc[mask, "volume"]
        med_h = vol_h.shift(1).rolling(vent, min_periods=min_p).median()
        med_vol.loc[mask] = med_h

    vol_ratio = df["volume"] / med_vol

    out = pd.DataFrame(
        {
            "close_pos": close_pos,
            "med_vol_hora": med_vol,
            "vol_ratio": vol_ratio,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_solape, mult, vent, umbral_pos, hold):
    ind = indicators(df, hora_solape, mult, vent, umbral_pos, hold)

    hour = ind["hour"]
    hora_prev = (hora_solape - 1) % 24

    # Condición de desequilibrio evaluada EN la barra previa al solape (una sola hora, sin contradicción)
    cond_signal = (
        (hour == hora_prev)
        & (ind["vol_ratio"] > mult)
        & (ind["close_pos"] < umbral_pos)
    ).fillna(False)

    # La entrada se produce en la barra SIGUIENTE (la del solape), no en la misma barra de la señal.
    prev_signal = cond_signal.shift(1).fillna(False)
    prev_hour = hour.shift(1)

    entries = prev_signal & (hour == hora_solape) & (prev_hour == hora_prev)
    entries = entries.fillna(False)

    signal_high = df["high"].shift(1)  # máximo de la barra de señal, visible en la barra de entrada

    exits = pd.Series(False, index=df.index)
    n = len(df)
    close_vals = df["close"].to_numpy()
    high_ref = signal_high.to_numpy()

    entry_positions = np.where(entries.to_numpy())[0]
    for i in entry_positions:
        target_high = high_ref[i]
        exit_pos = min(i + hold, n - 1)
        limit = min(i + hold, n - 1)
        for j in range(i + 1, limit + 1):
            if not np.isnan(target_high) and close_vals[j] > target_high:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits