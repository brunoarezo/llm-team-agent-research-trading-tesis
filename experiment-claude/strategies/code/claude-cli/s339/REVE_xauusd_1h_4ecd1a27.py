import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre_ini": (14, 21, "int"),
    "ventana": (1, 5, "int"),
    "caida_mult": (0.3, 1.5, "float"),
    "cierre_debil": (0.2, 0.6, "float"),
    "ma_len": (100, 300, "int"),
}


def indicators(df, hora_cierre_ini, ventana, caida_mult, cierre_debil, ma_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    ret = close - open_
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(24, min_periods=24).mean()

    rango = (high - low).replace(0, np.nan)
    cierre_pos = (close - low) / (rango + 1e-9)

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    hora = df.index.hour
    ventana_fin = (hora_cierre_ini + ventana) % 24
    if ventana_fin > hora_cierre_ini:
        en_ventana_cierre = (hora >= hora_cierre_ini) & (hora < ventana_fin)
    else:
        en_ventana_cierre = (hora >= hora_cierre_ini) | (hora < ventana_fin)
    en_ventana_cierre = pd.Series(en_ventana_cierre, index=df.index)

    caida_desproporcionada = (-ret) > (caida_mult * atr)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["atr24"] = atr
    out["cierre_pos"] = cierre_pos
    out["ma"] = ma
    out["en_ventana_cierre"] = en_ventana_cierre
    out["caida_desproporcionada"] = caida_desproporcionada
    out["cierre_debil_flag"] = cierre_pos < cierre_debil
    out["regimen_alcista"] = close > ma
    return out


def generate_signals(df, hora_cierre_ini, ventana, caida_mult, cierre_debil, ma_len):
    ind = indicators(df, hora_cierre_ini, ventana, caida_mult, cierre_debil, ma_len)
    close = df["close"]

    condicion = (
        ind["en_ventana_cierre"]
        & ind["caida_desproporcionada"]
        & ind["cierre_debil_flag"]
        & ind["regimen_alcista"]
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hold_bars = 8
    stop_mult = 1.5

    fecha = df.index.normalize() if hasattr(df.index, "normalize") else None

    ultima_entrada_por_fecha = {}
    in_position = False
    entry_idx = None
    entry_price = None
    recovery_target = None

    idx_pos = {ts: i for i, ts in enumerate(df.index)}

    i = 0
    close_vals = close.values
    atr_vals = ind["atr24"].values
    cond_vals = condicion.values
    prev_close_vals = close.shift(1).values

    while i < n:
        if in_position:
            bars_held = i - entry_idx
            ret_desde_entrada = (close_vals[i] - entry_price) / entry_price
            atr_stop = atr_vals[entry_idx]
            stop_hit = False
            if not np.isnan(atr_stop) and entry_price != 0:
                stop_level = -stop_mult * atr_stop / entry_price
                if ret_desde_entrada < stop_level:
                    stop_hit = True

            recovery_hit = (
                recovery_target is not None
                and not np.isnan(recovery_target)
                and close_vals[i] >= recovery_target
            )

            if bars_held >= hold_bars or stop_hit or recovery_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                entry_price = None
                recovery_target = None

        if not in_position and i > 0 and cond_vals[i]:
            dia = fecha[i] if fecha is not None else None
            ya_entro_hoy = dia is not None and ultima_entrada_por_fecha.get(dia, False)
            entry_i = i + 1
            if not ya_entro_hoy and entry_i < n:
                entries.iloc[entry_i] = True
                in_position = True
                entry_idx = entry_i
                entry_price = close_vals[entry_i] if entry_i < n else None
                recovery_target = prev_close_vals[i]
                if dia is not None:
                    ultima_entrada_por_fecha[dia] = True
                i = entry_i
                continue
        i += 1

    return entries, exits