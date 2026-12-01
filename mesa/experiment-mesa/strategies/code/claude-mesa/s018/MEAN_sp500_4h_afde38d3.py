import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_dd": (0.8, 2.5, "float"),
    "tgt_atr": (0.5, 3.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}

WINDOW = 36       # ventana fija, constante por diseño (ver razonamiento)
MAX_HOLD = 12     # tope de barras en posicion, constante (2 jornadas de 4h x6)
ATR_LEN = 20      # longitud fija del ATR usado para la salida


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, z_dd, tgt_atr, stop_atr):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    # Maximo de cierres de las WINDOW barras CERRADAS anteriores (excluye la actual)
    prev_close = close.shift(1)
    m_w = prev_close.rolling(WINDOW).max()

    # sigma_w: desviacion tipica de los retornos log de esas mismas WINDOW barras cerradas
    sigma_w = log_ret.shift(1).rolling(WINDOW).std()

    dd = np.log(close / m_w) / (sigma_w * np.sqrt(WINDOW))

    tr = _true_range(df)
    atr20 = tr.rolling(ATR_LEN).mean()

    out = pd.DataFrame(index=df.index)
    out["m_w"] = m_w
    out["sigma_w"] = sigma_w
    out["dd"] = dd
    out["atr20"] = atr20
    out["z_dd_threshold"] = -z_dd
    return out


def generate_signals(df, z_dd, tgt_atr, stop_atr):
    close = df["close"]
    ind = indicators(df, z_dd, tgt_atr, stop_atr)
    dd = ind["dd"]
    atr20 = ind["atr20"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_midnight = df.index.hour == 0

    raw_entry_cond = (dd <= -z_dd) & dd.notna()

    in_position = False
    entry_price = None
    entry_atr = None
    bars_in_pos = 0

    idx = df.index
    for i in range(n):
        if not in_position:
            if raw_entry_cond.iloc[i]:
                # la senal nacida en la barra de las 00:00 se descarta, no se traslada
                if is_midnight[i]:
                    continue
                if pd.isna(atr20.iloc[i]):
                    continue
                entries.iloc[i] = True
                in_position = True
                entry_price = close.iloc[i]
                entry_atr = atr20.iloc[i]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            c = close.iloc[i]
            hit_target = c >= entry_price + tgt_atr * entry_atr
            hit_stop = c <= entry_price - stop_atr * entry_atr
            hit_time = bars_in_pos >= MAX_HOLD

            if hit_target or hit_stop or hit_time:
                if is_midnight[i]:
                    # se pospone la salida a la barra siguiente
                    continue
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                entry_atr = None
                bars_in_pos = 0

    return entries, exits