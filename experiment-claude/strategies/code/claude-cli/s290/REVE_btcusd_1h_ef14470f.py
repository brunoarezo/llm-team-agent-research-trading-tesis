import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_barras": (4, 24, "int"),
    "umbral_atr": (0.8, 3.5, "float"),
    "percentil_vol": (60.0, 95.0, "float"),
    "frac_mecha": (0.3, 0.7, "float"),
    "recup_frac": (0.3, 0.8, "float"),
}


def indicators(df, caida_barras, umbral_atr, percentil_vol, frac_mecha, recup_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(24, min_periods=24).mean()

    caida_log = np.log(close / close.shift(caida_barras))
    umbral_dinamico = -umbral_atr * (atr / close)

    vol_rank = volume.rolling(200, min_periods=200).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    rango = (high - low).replace(0, np.nan)
    pos_cierre = (close - low) / rango

    objetivo_recuperacion = close.shift(caida_barras) - (1 - recup_frac) * (
        close.shift(caida_barras) - close
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["caida_log"] = caida_log
    out["umbral_dinamico"] = umbral_dinamico
    out["vol_rank_pct"] = vol_rank
    out["pos_cierre_rango"] = pos_cierre
    out["objetivo_recuperacion"] = objetivo_recuperacion
    return out


def generate_signals(df, caida_barras, umbral_atr, percentil_vol, frac_mecha, recup_frac):
    ind = indicators(df, caida_barras, umbral_atr, percentil_vol, frac_mecha, recup_frac)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    atr = ind["atr"]

    cond_caida = ind["caida_log"] <= ind["umbral_dinamico"]
    cond_volumen = ind["vol_rank_pct"] >= percentil_vol
    cond_absorcion = ind["pos_cierre_rango"] >= frac_mecha

    entry_signal = (cond_caida & cond_volumen & cond_absorcion).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hold_max = 12
    stop_atr = 1.5

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    objetivo = np.nan

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    atr_vals = atr.values
    obj_vals = ind["objetivo_recuperacion"].values
    entry_sig_vals = entry_signal.values

    for i in range(n):
        if in_position:
            barras_transcurridas = i - entry_idx
            precio_actual = close_vals[i]
            stop_nivel = entry_price - stop_atr * atr_vals[entry_idx] if not np.isnan(atr_vals[entry_idx]) else np.nan

            salir = False
            if not np.isnan(objetivo) and precio_actual >= objetivo:
                salir = True
            if barras_transcurridas >= hold_max:
                salir = True
            if not np.isnan(stop_nivel) and low_vals[i] <= stop_nivel:
                salir = True

            if salir:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                objetivo = np.nan
        else:
            if entry_sig_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                objetivo = obj_vals[i]

    return entries, exits