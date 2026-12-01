import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (18, 23, "int"),
    "ventana_horas": (2, 5, "int"),
    "pct_tics": (15, 45, "int"),
    "umbral_caida": (20, 90, "float"),
    "hold_bars": (2, 10, "int"),
}


def _en_franja(idx_hour, hora_inicio, ventana_horas):
    offsets = np.arange(ventana_horas)
    horas_franja = set(int((hora_inicio + o) % 24) for o in offsets)
    return idx_hour.isin(horas_franja)


def indicators(df, hora_inicio, ventana_horas, pct_tics, umbral_caida, hold_bars):
    close = df["close"]
    volume = df["volume"]
    hours = df.index.hour

    en_franja = pd.Series(_en_franja(hours, hora_inicio, ventana_horas), index=df.index)

    # Percentil del volumen de tics por hora del dia, usando solo historia pasada
    # (rolling por grupo de hora, sin mirar el futuro).
    lookback_dias = 20
    window = max(lookback_dias, 5)

    vol_rank_pct = pd.Series(np.nan, index=df.index)
    for h in range(24):
        mask_h = hours == h
        serie_h = volume.where(mask_h)
        serie_h_valid = serie_h.dropna()
        if len(serie_h_valid) == 0:
            continue
        # rango percentil usando ventana móvil de 'window' observaciones pasadas de esa hora
        roll_rank = serie_h_valid.rolling(window=window, min_periods=max(3, window // 4)).apply(
            lambda x: (x.iloc[:-1] < x.iloc[-1]).mean() * 100 if len(x) > 1 else np.nan,
            raw=False,
        )
        vol_rank_pct.loc[roll_rank.index] = roll_rank

    ret_barra = close.pct_change() * 100.0

    desplazamiento = -ret_barra  # positivo cuando cae

    nivel_previo = close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["en_franja"] = en_franja.astype(float)
    out["vol_rank_pct"] = vol_rank_pct
    out["ret_barra"] = ret_barra
    out["desplazamiento"] = desplazamiento
    out["nivel_previo"] = nivel_previo
    out["close"] = close
    return out


def generate_signals(df, hora_inicio, ventana_horas, pct_tics, umbral_caida, hold_bars):
    ind = indicators(df, hora_inicio, ventana_horas, pct_tics, umbral_caida, hold_bars)

    cond_franja = ind["en_franja"] > 0.5
    cond_tics_bajos = ind["vol_rank_pct"] < float(pct_tics)
    cond_caida = ind["ret_barra"] < (-float(umbral_caida) / 100.0)

    entry_cond = cond_franja & cond_tics_bajos & cond_caida
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    nivel_previo = ind["nivel_previo"]

    in_position = False
    entry_idx = -1
    nivel_objetivo = np.nan

    entry_positions = np.where(entry_cond.values)[0]
    entry_set = set(entry_positions.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
                nivel_objetivo = nivel_previo.iat[i]
        else:
            bars_held = i - entry_idx
            recupero = (not np.isnan(nivel_objetivo)) and (close.iat[i] >= nivel_objetivo)
            if bars_held >= hold_bars or recupero:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                nivel_objetivo = np.nan

    return entries, exits