import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_horas": (2, 6, "int"),
    "barras_caida": (2, 8, "int"),
    "umbral_atr": (0.5, 3.0, "float"),
    "hold_bars": (3, 16, "int"),
}


def _atr(df, periodo=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, ventana_horas, barras_caida, umbral_atr, hold_bars):
    atr = _atr(df, 14).shift(1)

    ret_caida = df["close"] / df["close"].shift(barras_caida) - 1.0

    rango = (df["high"] - df["low"]).replace(0, np.nan)
    posicion_cierre = (df["close"] - df["low"]) / rango

    hora_utc = df.index.hour
    dia_semana = df.index.dayofweek  # 0=lunes ... 4=viernes

    inicio_tramo = (21 - ventana_horas) % 24
    if inicio_tramo <= 21:
        en_tramo_horario = (hora_utc >= inicio_tramo) & (hora_utc < 21)
    else:
        en_tramo_horario = (hora_utc >= inicio_tramo) | (hora_utc < 21)

    en_dia_valido = dia_semana.isin([3, 4, 0])  # jueves, viernes, lunes

    umbral_retorno = -umbral_atr * (atr / df["close"].shift(1))

    max_previo = df["high"].shift(barras_caida).rolling(barras_caida).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_caida"] = ret_caida
    out["umbral_retorno"] = umbral_retorno
    out["posicion_cierre"] = posicion_cierre
    out["en_tramo_horario"] = en_tramo_horario.astype(float)
    out["en_dia_valido"] = en_dia_valido.astype(float)
    out["max_previo"] = max_previo
    return out


def generate_signals(df, ventana_horas, barras_caida, umbral_atr, hold_bars):
    ind = indicators(df, ventana_horas, barras_caida, umbral_atr, hold_bars)

    cond_tramo = ind["en_tramo_horario"] > 0.5
    cond_dia = ind["en_dia_valido"] > 0.5
    cond_caida = ind["ret_caida"] < ind["umbral_retorno"]
    cond_cierre_bajo = ind["posicion_cierre"] < (1.0 / 3.0)

    valid = (
        cond_tramo
        & cond_dia
        & cond_caida
        & cond_cierre_bajo
        & ind["atr"].notna()
        & ind["ret_caida"].notna()
        & ind["posicion_cierre"].notna()
        & ind["max_previo"].notna()
    )

    entries = valid.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high = df["high"].to_numpy()
    max_previo = ind["max_previo"].to_numpy()

    for i in entry_idx:
        objetivo = max_previo[i]
        limite = min(i + hold_bars, n - 1)
        salida_idx = limite
        for j in range(i + 1, limite + 1):
            if high[j] >= objetivo:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True

    return entries, exits