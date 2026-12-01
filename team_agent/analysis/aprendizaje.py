"""¿Aprende el equipo? Las cuatro métricas de la memoria v2 (decisions/0152).

QUÉ SE MIDE
    1. Admisión de reglas: cuántas propuestas del Aprendiz entran en la
       memoria y por qué salen las que salen. Con el criterio v1 fueron 45
       admitidas contra 625 descartes; si la v2 no mueve esto, la memoria
       sigue congelada y nada de lo demás puede mejorar por la vía normativa.
    2. Reparto del presupuesto por tipo de celda, reconstruyendo para cada
       sesión `s` el mapa `hasta_sesion = s - 1` —el que esa sesión vio—:
       `con_base` / `esteril_conocida` / `sin_explorar` / `resto`. Con la
       métrica guardián de CONCENTRACIÓN: un rebaño hacia una sola celda que
       funciona subiría la tasa y dañaría el HRP, que necesita estrategias
       poco correlacionadas.
    3. La curva: tasa por bloques de diez sesiones y rho de Spearman entre
       sesión y tasa (el método de decisions/0077), siempre a igual
       `config_sha` y `memory_mode`; Fisher contra la cola de `completa`.
    4. La proporción de vetos con motivo informativo: la señal que recibe
       quien propone. El ~44 % histórico citado en decisions anteriores es la
       cifra sobre TODAS las no aprobadas (`MotivosInformativos.todas`), que
       se mueve con la mezcla de etapas porque coder/optimizador siempre
       pasan el motivo entero; la cifra que mide lo que el saneado de
       evaluación realmente oculta es la de la población de gate
       (`gate_completo` / `gate_parcial` / `gate_oculto`, fix round 1 sobre
       Task 11).

    Ninguna mira el tramo de evaluación de una estrategia concreta: son
    recuentos y tasas sobre lo que ya está en la base.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from scipy.stats import fisher_exact, spearmanr

from team_agent.agents.motivos import OCULTO, motivo_para_el_equipo
from team_agent.agents.terreno import (
    MapaTerreno, celda_de, etapa_sql, familia_de, fundir, instrumento_agregado,
    mapa_de_terreno)
from team_agent.config.mercado_disponible import TIMEFRAMES
from team_agent.config.settings import MIN_ENVIOS_CELDA, SIN_EXPLORAR_MAX
from team_agent.persistence.team_memory_io import leer_cierres_memoria

TIPOS_DE_CELDA: tuple[str, ...] = ("con_base", "esteril_conocida", "sin_explorar", "resto")
TAMANO_BLOQUE = 10

# Etapa del mapa -> etapa que entiende `motivo_para_el_equipo` (Parte A): en
# el Coder y el optimizador el motivo pasa entero porque solo tocan el ajuste.
_ETAPA_DE_MOTIVO = {"coder": "coder", "optimizador": "optimizer"}


def tipo_de_celda(mapa: MapaTerreno, familia: str, timeframe: str, instrumento: str) -> str:
    """Qué clase de terreno era la celda para quien envió ahí."""
    c = celda_de(mapa, familia, timeframe, instrumento)
    envios = c.envios if c else 0
    if c is not None and c.aprobadas:
        return "con_base"
    if envios >= MIN_ENVIOS_CELDA:
        return "esteril_conocida"
    if envios <= SIN_EXPLORAR_MAX:
        return "sin_explorar"
    return "resto"


def envios_de_la_sesion(conn, team: str, session_num: int) -> list[tuple[str, str, str]]:
    """Las celdas (familia, timeframe, instrumento) de cada envío de una sesión.

    Misma regla de prefijo y mismo filtro de ids anómalos que `mapa_de_terreno`.
    """
    sql = ("SELECT UPPER(SUBSTR(id, 1, INSTR(id, '_') - 1)), LOWER(symbol), LOWER(timeframe)"
           " FROM strategies WHERE team = ? AND session_num = ? ORDER BY id")
    return [(familia_de(p or ""), t, instrumento_agregado(s))
            for p, s, t in conn.execute(sql, (team, session_num))
            if t in TIMEFRAMES and s]


@dataclass(frozen=True)
class RepartoSesion:
    sesion: int
    conteos: dict[str, int]
    envios: int
    celda_mas_usada: tuple[str, str, str] | None
    # Fracción de los envíos de la sesión en su celda más usada: el guardián.
    concentracion: float


def reparto_por_tipo_de_celda(conn, team: str, sesiones: list[int],
                              base: MapaTerreno | None = None) -> list[RepartoSesion]:
    """Para cada sesión, cómo repartió sus envíos según el mapa que vio.

    `base` es el mapa congelado de la semilla de la mesa (decisions/0151): la
    mesa vio su mapa más el del control, así que se la mide contra lo mismo.
    """
    salida = []
    for s in sesiones:
        mapa = mapa_de_terreno(conn, team, hasta_sesion=s - 1)
        if base is not None:
            mapa = fundir(mapa, base)
        envios = envios_de_la_sesion(conn, team, s)
        conteos = Counter(tipo_de_celda(mapa, *e) for e in envios)
        por_celda = Counter(envios)
        celda, n = por_celda.most_common(1)[0] if por_celda else (None, 0)
        salida.append(RepartoSesion(
            sesion=s, conteos={t: conteos.get(t, 0) for t in TIPOS_DE_CELDA},
            envios=len(envios), celda_mas_usada=celda,
            concentracion=n / len(envios) if envios else 0.0))
    return salida


@dataclass(frozen=True)
class Bloque:
    desde: int
    hasta: int
    ideas: int
    aprobadas: int

    @property
    def tasa(self) -> float:
        return self.aprobadas / self.ideas if self.ideas else 0.0


def tasa_por_bloque(filas, tamano: int = TAMANO_BLOQUE) -> list[Bloque]:
    """`filas` como las devuelve `mesa.comparar.sesiones`: (sesión, ideas,
    aprobadas), en orden. Bloques de `tamano` sesiones consecutivas de la lista
    (ya filtrada por `config_sha` y `memory_mode`); el último puede ser corto."""
    bloques = []
    for i in range(0, len(filas), tamano):
        trozo = filas[i:i + tamano]
        bloques.append(Bloque(trozo[0][0], trozo[-1][0],
                              sum(f[1] for f in trozo), sum(f[2] for f in trozo)))
    return bloques


@dataclass(frozen=True)
class Pendiente:
    rho: float | None
    p: float | None
    n: int


def pendiente(filas) -> Pendiente:
    """Spearman entre número de sesión y tasa de la sesión (decisions/0077).

    `None` con menos de tres sesiones o con una curva constante: ahí la
    correlación no está definida y un 0 sería una afirmación falsa.
    """
    puntos = [(n, a / i) for n, i, a in filas if i]
    if len(puntos) < 3:
        return Pendiente(None, None, len(puntos))
    rho, p = spearmanr([n for n, _ in puntos], [t for _, t in puntos])
    if rho != rho:  # NaN: curva constante
        return Pendiente(None, None, len(puntos))
    return Pendiente(float(rho), float(p), len(puntos))


def fisher(filas_a, filas_b) -> tuple[float, float]:
    """Fisher exacto de aprobadas/no aprobadas entre dos conjuntos de sesiones.
    Devuelve (p, razón de momios), con `filas_a` en la fila de arriba."""
    ia, aa = sum(f[1] for f in filas_a), sum(f[2] for f in filas_a)
    ib, ab = sum(f[1] for f in filas_b), sum(f[2] for f in filas_b)
    odds, p = fisher_exact([[aa, ia - aa], [ab, ib - ab]])
    return float(p), float(odds)


@dataclass(frozen=True)
class Admision:
    sesiones: int
    propuestas: int
    admitidas: int
    desalojadas_dormida: int
    desalojadas_neta: int

    @property
    def tasa(self) -> float:
        return self.admitidas / self.propuestas if self.propuestas else 0.0


def admision_de_reglas(experiment_dir, team: str, memory_mode: str | None = None) -> Admision:
    """Suma los sidecars del cierre de memoria (decisions/0149)."""
    cierres = [c for c in leer_cierres_memoria(experiment_dir, team)
               if memory_mode is None or c.get("memory_mode") == memory_mode]
    motivos = Counter(d["motivo"] for c in cierres for d in c["desalojadas"])
    return Admision(
        sesiones=len(cierres),
        propuestas=sum(len(c["propuestas"]) for c in cierres),
        admitidas=sum(len(c["admitidas"]) for c in cierres),
        desalojadas_dormida=motivos.get("dormida", 0),
        desalojadas_neta=motivos.get("neta", 0))


@dataclass(frozen=True)
class MotivosInformativos:
    """Dos poblaciones, no una (fix round 1 sobre Task 11, decisions/0152).

    `todas` es (informativos, total) sobre CUALQUIER no aprobada del rango.
    Coder y optimizador pasan el motivo entero por construcción de la etapa
    (`motivo_para_el_equipo` nunca los oculta), así que esta cifra se mueve
    con la MEZCLA de etapas de la base, no con cuánto esconde el saneado: si
    la mitad de las caídas son de coder, la cifra sube aunque el saneado de
    evaluación no haya cambiado un bit. Es la lectura "a ojo" de antes del fix
    (el ~44 % histórico citado en el módulo era esta cifra, sobre TODAS las
    filas, no sobre la población de gate).

    `gate_*` mide solo la población donde el saneado puede realmente ocultar
    algo: las filas con `veto_scope` no vacío, que es tanto el Risk Manager
    (gate determinista o veredicto del modelo) como el gate de costes del
    ajuste (decisions/0143) —este último escribe `veto_scope` sin dejar fila
    en `validation_reports`, así que `etapa_sql()` lo cuenta como
    "optimizador" aunque pasó por un gate con scope—. Coder/optimizador SIN
    ese scope (código que no compila, meseta no encontrada, stop inerte) no
    entran aquí porque ahí nunca hay nada que ocultar.

    `gate_completo` = el motivo entero es visible; `gate_parcial` = algún
    fragmento visible más el sufijo "; descartada en la evaluación";
    `gate_oculto` = `OCULTO` entero. Los tres suman `gate_total`.
    """
    todas: tuple[int, int]
    gate_total: int
    gate_completo: int
    gate_parcial: int
    gate_oculto: int


def motivos_informativos(conn, team: str, desde_sesion: int = 0,
                         hasta_sesion: int | None = None) -> MotivosInformativos:
    """Sobre las no aprobadas de un rango de sesiones: ver `MotivosInformativos`.

    Se pasa por el mismo saneado que usa el equipo (`motivo_para_el_equipo`,
    agents/motivos.py), con la misma regla de visibilidad: `etapa` igual que
    en el mapa de terreno (Coder/optimizador pasan el motivo entero) y
    `texto_libre` según si el Risk Manager fue consultado (H6, decisions/0152).

    "Consultado" sale de `validation_reports.risk_manager_consulted` cuando
    existe esa fila para la estrategia. No hace falta el respaldo de
    `VetoRecord.auto_veto_triggered` de la memoria: la única etapa donde
    `texto_libre` puede cambiar el resultado es "evaluación", y por
    construcción de `etapa_sql()` esa etapa exige que exista la fila en
    `validation_reports`; en Coder/optimizador la columna no existe y
    `texto_libre` se trata como `False`, que es exactamente lo que ya hacía
    el saneado para esas etapas.

    La población de gate se identifica con `veto_scope IS NOT NULL AND
    TRIM(veto_scope) NOT IN ('', '{}', 'null')`: coincide con la etapa de
    evaluación y además recoge el gate de costes del ajuste, que escribe
    `veto_scope` antes de que exista `validation_reports`.
    """
    sql = (f"""
        SELECT s.veto_reason, {etapa_sql()} AS etapa,
               CASE WHEN s.veto_scope IS NOT NULL
                     AND TRIM(s.veto_scope) NOT IN ('', '{{}}', 'null')
                    THEN 1 ELSE 0 END AS es_gate,
               (SELECT v.risk_manager_consulted FROM validation_reports v
                WHERE v.strategy_id = s.id ORDER BY v.created_at DESC LIMIT 1) AS consultado
        FROM strategies s
        WHERE s.team = ? AND s.session_num >= ? AND s.session_num <= ?
          AND s.status NOT IN ('ACTIVE', 'DORMANT')
    """)
    hasta = hasta_sesion if hasta_sesion is not None else 2 ** 31
    informativos = total = 0
    gate_total = gate_completo = gate_parcial = gate_oculto = 0
    sufijo_oculto = f"; {OCULTO}"
    for motivo, etapa, es_gate, consultado in conn.execute(sql, (team, desde_sesion, hasta)):
        total += 1
        texto_libre = bool(consultado) if consultado is not None else False
        resultado = motivo_para_el_equipo(
            motivo, etapa=_ETAPA_DE_MOTIVO.get(etapa), texto_libre=texto_libre)
        if resultado != OCULTO:
            informativos += 1
        if es_gate:
            gate_total += 1
            if resultado == OCULTO:
                gate_oculto += 1
            elif resultado.endswith(sufijo_oculto):
                gate_parcial += 1
            else:
                gate_completo += 1
    return MotivosInformativos((informativos, total), gate_total, gate_completo,
                               gate_parcial, gate_oculto)
