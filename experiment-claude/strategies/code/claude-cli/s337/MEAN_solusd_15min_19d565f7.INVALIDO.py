import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_caida": (3, 12, "int"),
    "k_sigma": (1.5, 5.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "rec_frac": (0.3, 0.8, "float"),
    "hold_max": (4, 40, "int"),
}


def _atr(df, periodo=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, n_caida, k_sigma, vol_mult, rec_frac, hold_max):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    atr14 = _atr(df, 14)

    # retorno acumulado del tramo de caída (barras cerradas, sin mirar al futuro)
    ret_caida = close / close.shift(n_caida) - 1.0
    ret_caida_norm = ret_caida / (atr14 / close)

    # firma de ejecución forzada: volumen de tics acumulado del tramo vs mediana histórica
    vol_tramo = df["volume"].rolling(n_caida).sum()
    vol_mediana = vol_tramo.rolling(500, min_periods=50).median()
    vol_ratio = vol_tramo / vol_mediana

    # mínimo y amplitud del tramo de caída (excluye la barra actual: caída previa)
    min_tramo_prev = low.shift(1).rolling(n_caida).min()
    amplitud_caida = (close.shift(n_caida) - min_tramo_prev).clip(lower=0)

    # régimen: SMA de largo plazo sobre barras cerradas
    ma_regimen = 100
    sma_regimen = close.rolling(ma_regimen, min_periods=ma_regimen).mean()

    # caída de tramo largo (4x) para distinguir derrumbe estructural de caída puntual
    ret_largo = close / close.shift(4 * n_caida) - 1.0

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["ret_caida_norm"] = ret_caida_norm
    out["vol_ratio"] = vol_ratio
    out["min_tramo_prev"] = min_tramo_prev
    out["amplitud_caida"] = amplitud_caida
    out["sma_regimen"] = sma_regimen
    out["ret_largo"] = ret_largo
    out["ret_caida"] = ret_caida
    out["close"] = close
    out["open"] = open_
    return out


def generate_signals(df, n_caida, k_sigma, vol_mult, rec_frac, hold_max):
    ind = indicators(df, n_caida, k_sigma, vol_mult, rec_frac, hold_max)
    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # (a) caída rápida y desproporcionada
    cond_caida = ind["ret_caida_norm"] < -k_sigma

    # (b) firma de ejecución forzada: expansión de actividad de tics
    cond_vol = ind["vol_ratio"] > vol_mult

    # (c) agotamiento confirmado: cierre por encima de apertura y por encima
    # del mínimo del tramo de caída (ya no domina la venta forzada)
    cond_agotamiento = (close > open_) & (close > ind["min_tramo_prev"])

    # (d) filtro de régimen: no operar contra un derrumbe estructural
    cond_regimen = (close > ind["sma_regimen"]) | (
        ind["ret_largo"] > 2.0 * ind["ret_caida"]
    )

    cond_entry = cond_caida & cond_vol & cond_agotamiento & cond_regimen
    cond_entry = cond_entry.fillna(False)

    in_position = False
    entry_idx = -1
    entry_atr = np.nan
    min_tramo_at_entry = np.nan
    amplitud_at_entry = np.nan

    close_vals = close.values
    low_vals = low.values
    min_tramo_vals = ind["min_tramo_prev"].values
    amp_vals = ind["amplitud_caida"].values
    atr_vals = ind["atr14"].values
    entry_cond_vals = cond_entry.values

    stop_atr = 1.0  # fijo, no libre (evita exceder 5 parámetros)

    for i in range(len(df)):
        if not in_position:
            if entry_cond_vals[i]:
                in_position = True
                entry_idx = i
                entry_atr = atr_vals[i]
                min_tramo_at_entry = min_tramo_vals[i]
                amplitud_at_entry = amp_vals[i]
                entries.iat[i] = True
        else:
            objetivo = min_tramo_at_entry + rec_frac * amplitud_at_entry
            stop = min_tramo_at_entry - stop_atr * entry_atr
            barras_en_pos = i - entry_idx

            hit_target = (not np.isnan(objetivo)) and (close_vals[i] >= objetivo)
            hit_stop = (not np.isnan(stop)) and (close_vals[i] <= stop)
            hit_hold = barras_en_pos >= hold_max

            if hit_target or hit_stop or hit_hold:
                exits.iat[i] = True
                in_position = False

    return entries, exits