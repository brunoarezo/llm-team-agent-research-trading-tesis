import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "paso_nivel_bps": (30, 400, "int"),
    "colchon_atr": (0.1, 1.5, "float"),
    "k_inval": (0.3, 3.0, "float"),
    "ventana_frescura": (10, 120, "int"),
}


def _core(df, paso_nivel_bps, colchon_atr, k_inval, ventana_frescura):
    """Calcula, solo sobre barras de hora != 0, el nivel/paso/ATR vigentes
    para cada barra t (usando exclusivamente informacion de barras
    anteriores a t) y simula la posicion para congelar nivel/paso/ATR
    mientras dura el trade. No usa ninguna informacion futura."""

    hour = df.index.hour
    mask = hour != 0

    sub = df.loc[mask, ["high", "low", "close"]].copy()

    # P_ref: cierre de la ULTIMA barra (de hora != 0) ANTERIOR a t.
    p_ref = sub["close"].shift(1)

    # True range de cada barra usando su propio high/low y el cierre previo
    # (misma referencia temporal que P_ref, nada de la barra t+1).
    prev_close = sub["close"].shift(1)
    tr = pd.concat(
        [
            sub["high"] - sub["low"],
            (sub["high"] - prev_close).abs(),
            (sub["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR_t = media de las 20 TR de las barras ANTERIORES a t (se excluye la
    # TR de la propia barra t con el shift final).
    atr = tr.rolling(20).mean().shift(1)

    # Escalera redonda {1,2,5}x10^e construida a partir de P_ref (barra
    # anterior), nunca a partir del cierre de la barra actual: por eso el
    # nivel queda siempre por ENCIMA de P_ref y la ruptura con el cierre
    # actual sigue siendo posible.
    bruto = p_ref * (paso_nivel_bps / 10000.0)
    bruto_pos = bruto.where(bruto > 0)
    e = np.floor(np.log10(bruto_pos))
    m = bruto_pos / (10.0**e)

    paso = pd.Series(np.nan, index=sub.index)
    paso = paso.where(~m.notna(), 0.0)
    cond1 = m < 1.4142
    cond2 = (~cond1) & (m < 3.1623)
    cond3 = (~cond1) & (~cond2) & (m < 7.0711)
    cond4 = (~cond1) & (~cond2) & (~cond3) & m.notna()

    factor = pd.Series(np.nan, index=sub.index)
    factor[cond1] = 1.0
    factor[cond2] = 2.0
    factor[cond3] = 5.0
    factor[cond4] = 10.0
    paso = factor * (10.0**e)

    nivel = paso * (np.floor(p_ref / paso) + 1.0)

    # Virginidad: el maximo de los highs de las `ventana_frescura` barras
    # ANTERIORES a t (shift(1) deja fuera la barra t) es estrictamente
    # menor que el nivel.
    roll_high_max = sub["high"].rolling(ventana_frescura).max().shift(1)
    virgen = roll_high_max < nivel

    valido = nivel.notna() & atr.notna() & paso.notna() & roll_high_max.notna()

    umbral_entrada = nivel + colchon_atr * atr
    raw_entry = valido & virgen & (sub["close"] >= umbral_entrada)

    entries_sub = pd.Series(False, index=sub.index)
    exits_sub = pd.Series(False, index=sub.index)
    nivel_vig = pd.Series(np.nan, index=sub.index)
    paso_vig = pd.Series(np.nan, index=sub.index)
    atr_vig = pd.Series(np.nan, index=sub.index)
    objetivo = pd.Series(np.nan, index=sub.index)
    invalidacion = pd.Series(np.nan, index=sub.index)

    in_pos = False
    f_nivel = f_paso = f_atr = np.nan

    closes = sub["close"].to_numpy()
    raw_arr = raw_entry.to_numpy()
    nivel_arr = nivel.to_numpy()
    paso_arr = paso.to_numpy()
    atr_arr = atr.to_numpy()

    entries_arr = np.zeros(len(sub), dtype=bool)
    exits_arr = np.zeros(len(sub), dtype=bool)
    nivel_vig_arr = np.full(len(sub), np.nan)
    paso_vig_arr = np.full(len(sub), np.nan)
    atr_vig_arr = np.full(len(sub), np.nan)
    objetivo_arr = np.full(len(sub), np.nan)
    inval_arr = np.full(len(sub), np.nan)

    for i in range(len(sub)):
        c = closes[i]
        if in_pos:
            target = f_nivel + f_paso
            stop = f_nivel - k_inval * f_atr
            nivel_vig_arr[i] = f_nivel
            paso_vig_arr[i] = f_paso
            atr_vig_arr[i] = f_atr
            objetivo_arr[i] = target
            inval_arr[i] = stop
            if c >= target or c <= stop:
                exits_arr[i] = True
                in_pos = False
        else:
            if not np.isnan(nivel_arr[i]):
                nivel_vig_arr[i] = nivel_arr[i]
                paso_vig_arr[i] = paso_arr[i]
                atr_vig_arr[i] = atr_arr[i]
                objetivo_arr[i] = nivel_arr[i] + paso_arr[i]
                inval_arr[i] = nivel_arr[i] - k_inval * atr_arr[i]
            if raw_arr[i]:
                entries_arr[i] = True
                in_pos = True
                f_nivel = nivel_arr[i]
                f_paso = paso_arr[i]
                f_atr = atr_arr[i]

    entries_sub = pd.Series(entries_arr, index=sub.index)
    exits_sub = pd.Series(exits_arr, index=sub.index)
    nivel_vig = pd.Series(nivel_vig_arr, index=sub.index)
    paso_vig = pd.Series(paso_vig_arr, index=sub.index)
    atr_vig = pd.Series(atr_vig_arr, index=sub.index)
    objetivo = pd.Series(objetivo_arr, index=sub.index)
    invalidacion = pd.Series(inval_arr, index=sub.index)

    return {
        "entries": entries_sub,
        "exits": exits_sub,
        "nivel": nivel_vig,
        "paso": paso_vig,
        "atr": atr_vig,
        "objetivo": objetivo,
        "invalidacion": invalidacion,
        "virgen": virgen.astype(float),
    }


def indicators(df, paso_nivel_bps, colchon_atr, k_inval, ventana_frescura):
    res = _core(df, paso_nivel_bps, colchon_atr, k_inval, ventana_frescura)

    out = pd.DataFrame(index=df.index)
    # Se reindexan los valores calculados solo sobre barras de hora != 0 al
    # indice completo. El ffill solo arrastra informacion PASADA (la ultima
    # barra valida de hora != 0), nunca futura; las barras de hora 0 quedan
    # con el ultimo valor vigente, sin participar en ningun calculo.
    out["nivel"] = res["nivel"].reindex(df.index).ffill()
    out["paso"] = res["paso"].reindex(df.index).ffill()
    out["atr"] = res["atr"].reindex(df.index).ffill()
    out["objetivo"] = res["objetivo"].reindex(df.index).ffill()
    out["invalidacion"] = res["invalidacion"].reindex(df.index).ffill()
    out["virgen"] = res["virgen"].reindex(df.index).ffill()
    return out


def generate_signals(df, paso_nivel_bps, colchon_atr, k_inval, ventana_frescura):
    res = _core(df, paso_nivel_bps, colchon_atr, k_inval, ventana_frescura)

    entries = res["entries"].reindex(df.index).fillna(False).astype(bool)
    exits = res["exits"].reindex(df.index).fillna(False).astype(bool)

    return entries, exits