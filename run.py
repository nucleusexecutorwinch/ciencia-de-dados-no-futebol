"""Roda os três modelos e imprime os números citados no README.

    python3 run.py elo
    python3 run.py poisson
    python3 run.py xg          # baixa ~190 MB da StatsBomb na primeira vez
    python3 run.py tudo
"""

import sys

from src import avaliacao as av
from src.dados import brasileirao_2025, chutes_copa_2022, premier_league
from src.models import distancia, angulo, atributos

GRADE_K = (5, 10, 15, 20, 30, 40)
GRADE_MANDO = (0, 15, 30, 45, 60, 90)
GRADE_XI = (0.001, 0.002, 0.003, 0.005)
GRADE_PRIOR = (0, 3, 5, 10)


def fmt(m):
    return (f"{m['jogos']:>4} jogos | log loss {m['log_loss']:.4f} | "
            f"Brier {m['brier']:.4f} | RPS {m['rps']:.4f} | acerto {m['acerto']:.1%}")


def secao(titulo):
    print(f"\n=== {titulo} ===")


def melhor_elo(partidas):
    grade, empate = av.calibrar_elo(partidas, GRADE_K, GRADE_MANDO)
    _, k, mando = grade[0]
    return k, mando, empate, grade


def elo(partidas):
    secao("Elo, Premier League (openfootball)")
    k, mando, empate, grade = melhor_elo(partidas)
    print(f"grade: {len(grade)} combinações de K e mando, escolha pelo log loss de 2017-18 a 2022-23")
    for ll, kk, mm in grade[:3]:
        print(f"  K={kk:<3} mando={mm:<3} log loss validação {ll:.4f}")
    print(f"escolhido: K={k}, mando={mando}, taxa de empate={empate:.4f}")
    prev, modelo = av.rodar_elo(partidas, k, mando, empate)
    print("teste 2023-24 e 2024-25:", fmt(av.avaliar(prev, av.TESTE)))
    print("ratings no fim de 2024-25:")
    top = sorted(modelo.ratings.items(), key=lambda t: -t[1])
    for t, r in top[:5]:
        print(f"  {t:<26} {r:7.1f}")
    print("  ...")
    for t, r in top[-3:]:
        print(f"  {t:<26} {r:7.1f}")
    return k, mando, empate, prev


def poisson(partidas):
    secao("Poisson, Premier League (openfootball)")
    grade = []
    for xi in GRADE_XI:
        for w in GRADE_PRIOR:
            prev = av.rodar_poisson(partidas, av.VALIDACAO, xi=xi, peso_prior=w)
            grade.append((av.avaliar(prev, av.VALIDACAO)["log_loss"], xi, w))
    grade.sort()
    print(f"grade: {len(grade)} combinações de xi e peso do prior, mesma validação do Elo")
    for ll, xi, w in grade[:3]:
        print(f"  xi={xi:<6} prior={w:<3} log loss validação {ll:.4f}")
    _, xi, w = grade[0]
    print(f"escolhido: xi={xi} por dia (meia-vida de {0.6931 / xi:.0f} dias), peso do prior={w}")
    prev = av.rodar_poisson(partidas, av.TESTE, xi=xi, peso_prior=w)
    print("teste 2023-24 e 2024-25:", fmt(av.avaliar(prev, av.TESTE)))
    return xi, w, prev


def comparar(partidas, prev_elo, prev_poi):
    secao("Comparação no teste (760 jogos que nenhum ajuste viu)")
    treino = [p for p in partidas if p.temporada in av.AQUECIMENTO | av.VALIDACAO]
    freq = av.frequencias(treino)
    teste = [p for p in partidas if p.temporada in av.TESTE]
    print(f"frequências 2015-16 a 2022-23: casa {freq[0]:.3f}, empate {freq[1]:.3f}, fora {freq[2]:.3f}")
    print("frequências       :", fmt(av.metricas([freq] * len(teste), [p.resultado for p in teste])))
    print("Elo               :", fmt(av.avaliar(prev_elo, av.TESTE)))
    print("Poisson           :", fmt(av.avaliar(prev_poi, av.TESTE)))
    real = av.frequencias(teste)
    print(f"no teste aconteceu: casa {real[0]:.3f}, empate {real[1]:.3f}, fora {real[2]:.3f}")
    secao("Vitórias do mandante por temporada")
    for t in sorted({p.temporada for p in partidas}):
        f = av.frequencias([p for p in partidas if p.temporada == t])
        print(f"  {t}: casa {f[0]:.1%}  empate {f[1]:.1%}  fora {f[2]:.1%}")


def brasil(k, mando, empate):
    secao("Brasileirão 2025 (openfootball), temporada inteira")
    jogos = brasileirao_2025()
    f = av.frequencias(jogos)
    gm = sum(p.gols_m for p in jogos) / len(jogos)
    gv = sum(p.gols_v for p in jogos) / len(jogos)
    print(f"{len(jogos)} jogos: casa {f[0]:.1%}, empate {f[1]:.1%}, fora {f[2]:.1%}; "
          f"gols por jogo: mandante {gm:.2f}, visitante {gv:.2f}")
    r = av.brasileirao(jogos, k, mando, empate)
    print(f"Poisson: mando h = {r['mando']:.3f}, base γ = {r['base']:.3f}")
    print(f"{'pos':>3} {'time':<24} {'pts':>3} {'Elo':>7} {'ataque':>7} {'defesa':>7}")
    for l in r["linhas"]:
        print(f"{l['pos']:>3} {l['time']:<24} {l['pontos']:>3} {l['elo']:7.1f} "
              f"{l['ataque']:7.3f} {l['defesa']:7.3f}")


def xg():
    secao("xG logístico, Copa do Mundo 2022 (StatsBomb Open Data)")

    def prog(i, n):
        print(f"\r  partidas lidas: {i}/{n}", end="", file=sys.stderr, flush=True)

    chutes = chutes_copa_2022(progresso=prog)
    print(file=sys.stderr)
    r = av.experimento_xg(chutes)
    print(f"{r['chutes_total']} chutes, {r['penaltis']} pênaltis fora do modelo")
    print(f"treino (fase de grupos): {r['treino']} chutes, {r['gols_treino']} gols, taxa {r['taxa_treino']:.4f}")
    print(f"teste (mata-mata):       {r['teste']} chutes, {r['gols_teste']} gols")
    print("coeficientes:", ", ".join(f"{n}={v:+.4f}" for n, v in r["coef"].items()))
    print(f"{'modelo':<30} {'log loss':>9} {'Brier':>7} {'soma xG':>8}")
    for l in r["resultado"]:
        print(f"{l['modelo']:<30} {l['log_loss']:9.4f} {l['brier']:7.4f} {l['soma_xg']:8.2f}")
    print("xG do modelo para chute de pé, de frente para o gol (y = 40):")
    for jardas in (6, 12, 18, 25, 30):
        c = {"x": 120 - jardas, "y": 40.0, "cabeca": False}
        cab = dict(c, cabeca=True)
        m = r["modelo"]
        print(f"  {jardas:>2} jardas: pé {m.prever(atributos(c)):.3f}  cabeça {m.prever(atributos(cab)):.3f}"
              f"  (ângulo {angulo(c['x'], c['y']):.3f} rad, distância {distancia(c['x'], c['y']):.0f})")


def main(arg):
    partidas = premier_league()
    if arg in ("elo", "tudo", "poisson"):
        k, mando, empate, prev_elo = elo(partidas)
    if arg in ("poisson", "tudo"):
        _, _, prev_poi = poisson(partidas)
        comparar(partidas, prev_elo, prev_poi)
    if arg in ("elo", "tudo"):
        brasil(k, mando, empate)
    if arg in ("xg", "tudo"):
        xg()


if __name__ == "__main__":
    escolha = sys.argv[1] if len(sys.argv) > 1 else "tudo"
    if escolha not in ("elo", "poisson", "xg", "tudo"):
        sys.exit(__doc__)
    main(escolha)
