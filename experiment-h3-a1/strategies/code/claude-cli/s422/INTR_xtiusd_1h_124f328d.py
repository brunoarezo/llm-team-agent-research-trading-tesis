import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 18, "int"),
    "hora_ref": (3, 11, "int"),
    "min_caida": (0.2, 1.5, "float"),
    "hold_bars": (1, 8, "int"),
    "tp_atr": (0.5, 2.5, "float"),
}


def _atr(df, periodo=14):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / periodo, min_periods=periodo, adjust=False).mean()
    return atr


def indicators(df, hora_entrada, hora_ref, min_caida, hold_bars, tp_atr):
    close = df["close"]
    atr = _atr(df, 14)

    dia = df.index.date
    dia_ser = pd.Series(dia, index=df.index)
    hora = df.index.hour

    # close de la barra de referencia (hora_ref) del mismo día, propagado hacia adelante
    ref_close = close.where(hora == hora_ref)
    ref_close = ref_close.groupby(dia_ser).ffill()

    ret_desde_ref = (close - ref_close) / ref_close

    min3 = close.shift(1).rolling(3, min_periods=3).min()
    descenso_frenado = close > min3

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ref_close"] = ref_close
    out["ret_desde_ref"] = ret_desde_ref
    out["umbral_caida"] = -min_caida * atr / close.where(close != 0)
    out["descenso_frenado"] = descenso_frenado.astype(float)
    out["hora"] = hora
    out["dia"] = dia_ser.values
    return out


def generate_signals(df, hora_entrada, hora_ref, min_caida, hold_bars, tp_atr):
    ind = indicators(df, hora_entrada, hora_ref, min_caida, hold_bars, tp_atr)
    close = df["close"]
    atr = ind["atr"]
    hora = ind["hora"]
    dia_ser = pd.Series(ind["dia"].values, index=df.index)

    caida_suficiente = ind["ret_desde_ref"] < (-min_caida * atr / close.where(close != 0))
    es_hora_entrada = hora == hora_entrada
    tiene_ref_valido = ind["ref_close"].notna() & ind["atr"].notna()

    entries = (
        es_hora_entrada
        & tiene_ref_valido
        & caida_suficiente
        & (ind["descenso_frenado"] > 0)
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    dia_arr = dia_ser.to_numpy()

    # último índice de cada día (para cierre forzoso de la sesión)
    dia_codes = pd.factorize(dia_arr)[0]
    last_idx_of_day = {}
    for i, code in enumerate(dia_codes):
        last_idx_of_day[code] = i

    for i in entry_idx:
        entry_price = close_arr[i]
        entry_atr = atr_arr[i]
        if not np.isfinite(entry_atr) or entry_atr <= 0:
            continue
        tp_price = entry_price + tp_atr * entry_atr
        code = dia_codes[i]
        day_last = last_idx_of_day.get(code, n - 1)

        max_j = min(i + hold_bars, day_last, n - 1)
        exit_j = max_j
        for j in range(i + 1, max_j + 1):
            if close_arr[j] >= tp_price:
                exit_j = j
                break
        exits.iloc[exit_j] = True

    return entries, exits