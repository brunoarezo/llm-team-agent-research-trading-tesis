"""Anexar barras nuevas al final de un parquet de precios sin reescribir las viejas.

LA REGLA
    Las barras que ya estaban quedan **idénticas**: mismos valores, mismos
    dtypes, mismo orden. Solo se agregan filas estrictamente posteriores a la
    última barra. El seguimiento de las carteras compara el prefijo de cada
    serie con la versión que las fijó, y un parquet "refrescado" desde cero
    —aunque venga del mismo proveedor— es la forma más fácil de romper ese
    prefijo sin que nadie lo note.

REVISIONES DEL PROVEEDOR
    Algunos proveedores corrigen barras pasadas. Se detecta pidiendo la
    descarga con unos días de solapamiento y comparando OHLC barra a barra
    sobre el tramo común. Si difieren, se avisa y NO se anexa: los datos
    nuevos vendrían de una historia distinta de la que ya está publicada. El
    volumen se compara aparte y solo se anota, porque el conteo de ticks sí
    cambia entre descargas del mismo terminal sin que el precio cambie.

EL MANIFIESTO
    `_seguimiento.json` junto a los parquets guarda, por símbolo, la huella
    (SHA-256) de las filas que había la primera vez que se anexó. Antes de
    anexar se verifica que esas filas siguen dando la misma huella: si alguien
    re-ingestó el parquet desde un .txt, se para acá y no encima.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNAS = ("open", "high", "low", "close", "volume")
PRECIOS = ("open", "high", "low", "close")

# Tolerancia relativa para decir que dos precios son el mismo. La descarga del
# terminal y el parquet pueden diferir en el último bit de un float (2,2e-16 en
# eurusd, gbpusd y usdcad) con idéntico precio impreso: una comparación exacta lo
# tomaba por revisión del proveedor y frenaba el anexado (decisions/0134). Un
# cambio real es de al menos un tick (~1e-5 relativo en FX de cinco dígitos,
# ~1e-7 en BTC a 100.000): cinco órdenes por encima de esto, así que no puede
# ocultar una revisión.
RTOL_PRECIO = 1e-12

# El proveedor corrige las últimas barras de los símbolos 24/7 (ethusd: una barra
# de ~45 min marcada como revisión en cada corrida durante una semana). Si TODAS
# las barras revisadas caen dentro de esta ventana, medida desde la última barra
# guardada, la revisión se acepta: lo guardado queda como estaba (nunca se
# reescribe), se anexa lo nuevo y se anota en el manifiesto. Una sola barra
# revisada más vieja sigue bloqueando como siempre.
VENTANA_REVISION_RECIENTE = pd.Timedelta(hours=12)   # 144 barras de M5
MAX_REVISIONES_ANOTADAS = 20
MANIFIESTO = "_seguimiento.json"


@dataclass
class Anexado:
    simbolo: str
    anexadas: int
    ultima_barra: pd.Timestamp | None
    revisado: bool
    primera_revisada: pd.Timestamp | None
    barras_revisadas: int
    volumen_distinto: int
    solapadas: int
    revisadas_recientes: bool = False

    def resumen(self) -> str:
        if self.revisadas_recientes:
            nota = (f"revisión reciente aceptada: {self.barras_revisadas} barras "
                    f"(la primera, {self.primera_revisada}); se conservan las guardadas")
            if self.anexadas == 0:
                return nota
            return f"+{self.anexadas} barras hasta {self.ultima_barra}; {nota}"
        if self.revisado and self.anexadas == 0:
            return (f"REVISADO: {self.barras_revisadas} barras del histórico cambiaron en el "
                    f"proveedor (la primera, {self.primera_revisada}); no se anexó nada")
        texto = f"+{self.anexadas} barras hasta {self.ultima_barra}"
        if self.revisado:
            texto += f" (REVISADO y forzado: {self.barras_revisadas} barras viejas difieren)"
        return texto


def huella(df: pd.DataFrame) -> str:
    """SHA-256 de índice y valores. Se recalcula sobre el prefijo para saber si sigue igual."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(df.index.to_numpy().view("int64")).tobytes())
    for c in COLUMNAS:
        h.update(np.ascontiguousarray(df[c].to_numpy()).tobytes())
    return h.hexdigest()


def _normalizar(nuevo: pd.DataFrame, como: pd.DataFrame) -> pd.DataFrame:
    faltan = [c for c in COLUMNAS if c not in nuevo.columns]
    if faltan:
        raise ValueError(f"a las barras nuevas les faltan columnas: {faltan}")
    n = nuevo[list(COLUMNAS)].copy()
    n.index = pd.DatetimeIndex(n.index).astype(como.index.dtype)
    n.index.name = como.index.name
    n = n[~n.index.duplicated(keep="last")].sort_index()
    for c in COLUMNAS:
        n[c] = n[c].astype(como[c].dtype)
    return n


def anexar(viejo: pd.DataFrame, nuevo: pd.DataFrame, simbolo: str = "") -> tuple[pd.DataFrame, Anexado]:
    """Devuelve (viejo + barras posteriores, informe). No escribe nada."""
    if viejo.empty:
        raise ValueError("el parquet base está vacío; para la primera carga usar ingest_data")
    nuevo = _normalizar(nuevo, viejo)
    ultima = viejo.index[-1]
    comun = viejo.index.intersection(nuevo.index)
    if len(comun) == 0:
        raise ValueError(
            f"las barras nuevas no solapan con las viejas (viejas hasta {ultima}, nuevas desde "
            f"{nuevo.index[0]}): sin solapamiento no se puede saber si el proveedor revisó el histórico")

    v, n = viejo.loc[comun, list(PRECIOS)], nuevo.loc[comun, list(PRECIOS)]
    distintas = (~np.isclose(v.to_numpy(), n.to_numpy(), rtol=RTOL_PRECIO, atol=0.0)).any(axis=1)
    vol_distinto = int((viejo.loc[comun, "volume"].to_numpy() != nuevo.loc[comun, "volume"].to_numpy()).sum())
    revisado = bool(distintas.any())
    recientes = revisado and bool((comun[distintas] >= ultima - VENTANA_REVISION_RECIENTE).all())

    posteriores = nuevo[nuevo.index > ultima]
    salida = pd.concat([viejo, posteriores]) if len(posteriores) else viejo.copy()
    informe = Anexado(
        simbolo=simbolo, anexadas=len(posteriores),
        ultima_barra=salida.index[-1], revisado=revisado and not recientes,
        primera_revisada=comun[int(np.argmax(distintas))] if revisado else None,
        barras_revisadas=int(distintas.sum()), volumen_distinto=vol_distinto,
        solapadas=len(comun), revisadas_recientes=recientes,
    )
    return salida, informe


def leer_manifiesto(carpeta: Path) -> dict:
    f = Path(carpeta) / MANIFIESTO
    return json.loads(f.read_text("utf-8")) if f.exists() else {}


def _escribir_manifiesto(carpeta: Path, m: dict) -> None:
    (Path(carpeta) / MANIFIESTO).write_text(
        json.dumps(m, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")


def anexar_parquet(ruta: Path, nuevo: pd.DataFrame, anexar_aunque_revisado: bool = False) -> Anexado:
    """Anexa a `ruta` y actualiza el manifiesto de su carpeta. Escritura atómica.

    Antes de anexar comprueba que las filas base siguen dando la huella anotada
    la primera vez; después de escribir relee y comprueba que el prefijo quedó
    idéntico. Si algo de eso falla, el parquet original no se toca.
    """
    ruta = Path(ruta)
    simbolo = ruta.stem
    viejo = pd.read_parquet(ruta)
    manifiesto = leer_manifiesto(ruta.parent)
    entrada = manifiesto.get(simbolo)
    if entrada is None:
        entrada = {"filas_base": len(viejo), "huella_base": huella(viejo),
                   "ultima_barra_base": viejo.index[-1].isoformat()}
    elif huella(viejo.iloc[:entrada["filas_base"]]) != entrada["huella_base"]:
        raise ValueError(
            f"{simbolo}: las primeras {entrada['filas_base']} filas ya no dan la huella anotada en "
            f"{MANIFIESTO}; el parquet se reescribió desde otra fuente y anexar encima mezclaría dos historias")

    salida, informe = anexar(viejo, nuevo, simbolo)
    if informe.revisado and not anexar_aunque_revisado:
        informe.anexadas, informe.ultima_barra = 0, viejo.index[-1]
        return informe
    if informe.revisadas_recientes:
        anotadas = entrada.get("revisiones_recientes_aceptadas", [])
        anotadas.append({"primera": informe.primera_revisada.isoformat(),
                         "barras": informe.barras_revisadas,
                         "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        entrada["revisiones_recientes_aceptadas"] = anotadas[-MAX_REVISIONES_ANOTADAS:]
    if informe.anexadas == 0:
        if informe.revisadas_recientes:
            manifiesto[simbolo] = entrada
            _escribir_manifiesto(ruta.parent, manifiesto)
        return informe

    temporal = ruta.with_name(ruta.name + ".tmp")
    salida.to_parquet(temporal)
    releido = pd.read_parquet(temporal)
    if not releido.iloc[:len(viejo)].equals(viejo):
        temporal.unlink()
        raise RuntimeError(f"{simbolo}: el prefijo cambió al reescribir el parquet; se descarta")
    os.replace(temporal, ruta)

    entrada.update({
        "filas": len(salida), "ultima_barra": salida.index[-1].isoformat(),
        "anexado_el": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "revisado_y_forzado": bool(informe.revisado),
    })
    manifiesto[simbolo] = entrada
    _escribir_manifiesto(ruta.parent, manifiesto)
    return informe
