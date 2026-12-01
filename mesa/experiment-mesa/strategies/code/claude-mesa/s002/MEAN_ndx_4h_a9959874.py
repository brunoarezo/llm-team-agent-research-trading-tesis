import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_racha": (2, 6, "int"),
    "umbral_caida": (0.5, 2.0, "float"),
    "hold_max": (2, 12, "int"),
}


def _atr(df, periodo=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=periodo, min_periods=periodo).mean()
    return atr


def indicators(df, k_racha, umbral_caida, hold_max):
    close = df["close"]
    atr14 = _atr(df, 14)

    # Racha de cierres estrictamente descendentes (longitud acumulada)
    down_step = (close < close.shift(1)).astype(int)
    racha_len = down_step.copy().astype(float)
    racha_len.iloc[0] = 0.0
    for i in range(1, len(close)):
        if down_step.iloc[i] == 1:
            racha_len.iloc[i] = racha_len.iloc[i - 1] + 1
        else:
            racha_len.iloc[i] = 0.0

    close_inicio_racha = close.shift(k_racha)
    caida_acumulada = close_inicio_racha - close
    caida_en_atr = caida_acumulada / atr14

    hora_broker = df.index.hour
    franja_contado = pd.Series(
        np.isin(hora_broker, [16, 20]), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["racha_len"] = racha_len
    out["close_inicio_racha"] = close_inicio_racha
    out["caida_acumulada"] = caida_acumulada
    out["caida_en_atr"] = caida_en_atr
    out["franja_contado"] = franja_contado.astype(float)
    return out


def generate_signals(df, k_racha, umbral_caida, hold_max):
    close = df["close"]
    ind = indicators(df, k_racha, umbral_caida, hold_max)

    atr14 = ind["atr14"]
    racha_len = ind["racha_len"]
    close_inicio_racha = ind["close_inicio_racha"]
    caida_en_atr = ind["caida_en_atr"]
    franja_contado = ind["franja_contado"] > 0.5

    racha_ok = racha_len >= k_racha
    caida_ok = caida_en_atr >= umbral_caida
    atr_valido = atr14.notna()
    base_ok = racha_ok & caida_ok & atr_valido

    señal_entrada = base_ok & franja_contado

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada = -1
    objetivo = np.nan
    stop = np.nan

    hora_broker = df.index.hour

    for i in range(n):
        if not en_posicion:
            if señal_entrada.iloc[i]:
                entries.iloc[i] = True
                en_posicion = True
                barra_entrada = i
                objetivo = close_inicio_racha.iloc[i]
                stop = close.iloc[i] - 2.0 * atr14.iloc[i]
        else:
            barras_transcurridas = i - barra_entrada
            cierre_actual = close.iloc[i]

            objetivo_hit = cierre_actual > objetivo
            tiempo_hit = barras_transcurridas >= hold_max
            stop_hit = cierre_actual < stop

            if objetivo_hit or tiempo_hit or stop_hit:
                if hora_broker[i] == 0:
                    # barra no operable: difiere el cierre a la siguiente
                    continue
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                objetivo = np.nan
                stop = np.nan

    return entries, exits