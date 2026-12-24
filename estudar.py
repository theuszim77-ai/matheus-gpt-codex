"""Estudo continuo na nuvem (roda no GitHub Actions, mesmo com PC e Render desligados).

Cada execucao estuda alguns temas novos e grava em data/estudos.txt e data/user_qa.txt.
"""
import os

import estudo


def main():
    try:
        rodadas = int(os.environ.get("RODADAS", "6") or 6)
    except ValueError:
        rodadas = 6
    feitos = 0
    for _ in range(max(1, rodadas)):
        try:
            if not estudo.estudar_um():
                break
            feitos += 1
        except Exception as exc:
            print("erro:", exc, flush=True)
    total = len(estudo.ler_estudos())
    print(f"Estudados agora: {feitos}. Total guardado: {total}", flush=True)


if __name__ == "__main__":
    main()
