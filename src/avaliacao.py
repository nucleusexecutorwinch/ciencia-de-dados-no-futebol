"""Backtests: cada previsão usa só jogos que já tinham acontecido."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import timedelta

from .models import (
    CASA, EMPATE, FORA, Elo, Poisson, XGLogistico, NOMES_ATRIBUTOS, atributos,
    acerto, brier, brier_binario, log_loss, log_loss_binario, rps,
)

# Premier League: 2015-16 e 2016-17 aquecem os ratings, 2017-18 a 2022-23
# escolhem os parâmetros, 2023-24 e 2024-25 são o teste, que nenhum
# ajuste viu.
AQUECIMENTO = {"2015-16", "2016-17"}
VALIDACAO = {"2017-18", "2018-19", "2019-20", "2020-21", "2021-22", "2022-23"}
TESTE = {"2023-24", "2024-25"}


def metricas(probs: list, resultados: list) -> dict:
    return {
        "jogos": len(probs),
        "log_loss": log_loss(probs, resultados),
        "brier": brier(probs, resultados),
        "rps": rps(probs, resultados),
        "acerto": acerto(probs, resultados),
    }


def frequencias(partidas: list) -> tuple:
    c = Counter(p.resultado for p in partidas)
    n = len(partidas)
    return (c[CASA] / n, c[EMPATE] / n, c[FORA] / n)


# --------------------------------------------------------------------------
# Elo
# --------------------------------------------------------------------------

def rodar_elo(partidas: list, k: float, mando: float, taxa_empate: float) -> list:
    """Percorre os jogos em ordem e guarda a previsão feita antes de cada um."""
    elo = Elo(k=k, mando=mando, taxa_empate=taxa_empate)
    times_por_temporada = defaultdict(set)
    for p in partidas:
        times_por_temporada[p.temporada] |= {p.mandante, p.visitante}
    atual = None
    previsoes = []
    for p in partidas:
        if p.temporada != atual:
            elo.nova_temporada(times_por_temporada[p.temporada])
            atual = p.temporada
        previsoes.append((p, elo.probabilidades(p.mandante, p.visitante)))
        elo.atualizar(p)
    return previsoes, elo


def avaliar(previsoes: list, temporadas: set) -> dict:
    sel = [(p, pr) for p, pr in previsoes if p.temporada in temporadas]
    return metricas([pr for _, pr in sel], [p.resultado for p, _ in sel])


def calibrar_elo(partidas: list, ks=(10, 15, 20, 25, 30, 40), mandos=(0, 30, 60, 90)):
    """Busca em grade. Escolhe pelo log loss nas temporadas de validação."""
    empate = frequencias([p for p in partidas if p.temporada in AQUECIMENTO | VALIDACAO])[EMPATE]
    grade = []
    for k in ks:
        for m in mandos:
            prev, _ = rodar_elo(partidas, k, m, empate)
            grade.append((avaliar(prev, VALIDACAO)["log_loss"], k, m))
    grade.sort()
    return grade, empate


# --------------------------------------------------------------------------
# Poisson
# --------------------------------------------------------------------------

def rodar_poisson(partidas: list, temporadas: set, xi: float = 0.0019,
                  janela_dias: int = 730, peso_prior: float = 3.0) -> list:
    """Reajusta o modelo uma vez por semana com os jogos anteriores.

    Time recém-promovido não tem jogos na janela; ele começa com a média
    de ataque e defesa dos times que caíram na temporada anterior, como
    no Elo.
    """
    alvo = [p for p in partidas if p.temporada in temporadas]
    semanas = defaultdict(list)
    for p in alvo:
        ano, sem, _ = p.data.isocalendar()
        semanas[(ano, sem)].append(p)

    ordem_temp = sorted({p.temporada for p in partidas})
    times_temp = defaultdict(set)
    for p in partidas:
        times_temp[p.temporada] |= {p.mandante, p.visitante}

    prior_cache = {}
    previsoes = []
    for chave in sorted(semanas):
        jogos = semanas[chave]
        inicio = min(p.data for p in jogos)
        hist = [p for p in partidas
                if p.data < inicio and (inicio - p.data).days <= janela_dias]
        temp = jogos[0].temporada
        if temp not in prior_cache:
            prior_cache[temp] = _prior_promovidos(partidas, ordem_temp, times_temp, temp, xi)
        modelo = Poisson(xi=xi).ajustar(hist, referencia=inicio - timedelta(days=1),
                                        prior=prior_cache[temp], peso_prior=peso_prior)
        for p in jogos:
            previsoes.append((p, modelo.probabilidades(p.mandante, p.visitante)))
    previsoes.sort(key=lambda t: t[0].data)
    return previsoes


def _prior_promovidos(partidas, ordem_temp, times_temp, temp, xi):
    i = ordem_temp.index(temp)
    if i == 0:
        return {}
    anterior = ordem_temp[i - 1]
    jogos_ant = [p for p in partidas if p.temporada == anterior]
    m = Poisson(xi=xi).ajustar(jogos_ant)
    cairam = times_temp[anterior] - times_temp[temp]
    subiram = times_temp[temp] - times_temp[anterior]
    if not cairam:
        return {}
    a = sum(m.ataque[t] for t in cairam) / len(cairam)
    d = sum(m.defesa[t] for t in cairam) / len(cairam)
    return {t: (a, d) for t in subiram}


# --------------------------------------------------------------------------
# Exemplo com o Brasileirão 2025
# --------------------------------------------------------------------------

def tabela(partidas: list) -> list:
    pts = defaultdict(int)
    saldo = defaultdict(int)
    for p in partidas:
        saldo[p.mandante] += p.gols_m - p.gols_v
        saldo[p.visitante] += p.gols_v - p.gols_m
        if p.resultado == CASA:
            pts[p.mandante] += 3
        elif p.resultado == FORA:
            pts[p.visitante] += 3
        else:
            pts[p.mandante] += 1
            pts[p.visitante] += 1
    return sorted(pts, key=lambda t: (-pts[t], -saldo[t])), pts


def brasileirao(partidas: list, k: float, mando: float, taxa_empate: float) -> dict:
    """Elo e Poisson ajustados na temporada inteira, ao lado da tabela real."""
    _, elo = rodar_elo(partidas, k, mando, taxa_empate)
    poi = Poisson(xi=0.0).ajustar(partidas)
    ordem, pts = tabela(partidas)
    linhas = []
    for pos, t in enumerate(ordem, 1):
        linhas.append({
            "pos": pos, "time": t, "pontos": pts[t],
            "elo": elo.ratings[t],
            "ataque": poi.ataque[t], "defesa": poi.defesa[t],
        })
    return {"linhas": linhas, "mando": poi.mando, "base": poi.base}


# --------------------------------------------------------------------------
# xG
# --------------------------------------------------------------------------

def experimento_xg(chutes: list) -> dict:
    """Treina na fase de grupos da Copa 2022 e testa no mata-mata.

    Pênaltis ficam fora: saem sempre do mesmo ponto, e qualquer modelo
    de posição daria a eles um valor só.
    """
    sem_pen = [c for c in chutes if c["tipo"] != "Penalty"]
    treino = [c for c in sem_pen if c["fase"] == "Group Stage"]
    teste = [c for c in sem_pen if c["fase"] != "Group Stage"]

    modelo = XGLogistico().ajustar([atributos(c) for c in treino], [c["gol"] for c in treino])
    taxa = sum(c["gol"] for c in treino) / len(treino)

    ys = [c["gol"] for c in teste]
    nosso = [modelo.prever(atributos(c)) for c in teste]
    sb = [c["xg_statsbomb"] for c in teste]
    const = [taxa] * len(teste)

    def linha(nome, ps):
        return {"modelo": nome, "log_loss": log_loss_binario(ps, ys),
                "brier": brier_binario(ps, ys), "soma_xg": sum(ps)}

    return {
        "chutes_total": len(chutes),
        "penaltis": len(chutes) - len(sem_pen),
        "treino": len(treino), "gols_treino": sum(c["gol"] for c in treino),
        "teste": len(teste), "gols_teste": sum(ys),
        "taxa_treino": taxa,
        "coef": dict(zip(NOMES_ATRIBUTOS, modelo.coef)),
        "resultado": [
            linha("taxa constante do treino", const),
            linha("logístico deste repositório", nosso),
            linha("statsbomb_xg (referência)", sb),
        ],
        "modelo": modelo,
    }
