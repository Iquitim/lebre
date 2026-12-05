# Correção numérica isolada da v0.55: critérios antes da execução

Comparar contra a tag v0.4.1 (f2eeed65032b6579fa116ce09a706e5d59afe63c), sem mudar a arquitetura nem a versão. Exigir suite existente e novos testes extremos, preservação exata dos valores e decisões na coorte de regressão quando comparados na mesma máquina, preservação dos eventos estruturais e previsões pontuais nos três medidores de avisos conhecidos e no controle Norbert, além de suprimir os avisos nas operações corrigidas. Medir custo analítico (operação modelada) e tempo de execução fatiado em pares na mesma máquina; tolerância para regressão na mediana pareada de tempo de no máximo 5% por cenário. Não inferir ausência de overflow em todo o modelo. Não mesclar nem publicar.

## Reprodução

A comparação usa a mesma API pública `Lebre.step`. Em dois checkouts, chame o mesmo `dev/verify_numeric.py replay` mudando apenas `PYTHONPATH` para o `src` do checkout correspondente. O script compara hashes de pontos/intervalos, sugestões/decisões de estrutura, custo analítico e avisos. Opcionalmente forneça `--real DIRETORIO` com `.npz` contendo `X,y,q` para os quatro medidores de água gelada do diagnóstico. Use `run04.bdg` da [pesquisa](https://github.com/Iquitim/lebre-research/tree/734152b823053b844438537ebc3e4e725862a91c/experiments/LEBRE-V0.56-DIAG-06), com o mesmo CSV/meteorologia do VAL-04 e os IDs `Eagle_food_Jennifer`, `Eagle_office_Yadira`, `Eagle_office_Elias` e `Eagle_office_Norbert`. Nenhum dado bruto é versionado.

Para o custo real, use `python dev/compare_numeric_timing.py --baseline CAMINHO_TAG_0_4_1 --candidate . --reps 9`. Em Linux, pode fixar o processo em um único núcleo permitido, com `taskset -c`. Cada cenário processa 8.000 passos; a ordem antes/depois alterna a cada par. O modelo analítico não conta conversões Python e controle extra de erros, por isso a cronometria é reportada separadamente.

## Resultados locais

- A tag v0.4.1 na referência contém os mesmos 12 arquivos Python (verificados byte a byte) que o wheel público v0.4.1.
- 16 séries de regressão e quatro medidores BDG2, **332.176 passos em cada versão**. Pontos previstos, limites dos intervalos, eventos de mudança estrutural e custo analítico idênticos nas comparações locais. Ver `numeric_replay.json`.
- No Elias, os 112 avisos do pacote real (9 quadrados, 94 multiplicações e 9 divisões) baixaram para zero; os outros três já não exibiam avisos no pacote publicado. Não confundir com os 230 avisos do protótipo de pesquisa, que tem mais variantes e executa outra trajetória de código.
- Nove pares de tempo por cenário, fixados em um núcleo lógico e com um thread de BLAS. Mediana relativa: comum +2,64%, estrutural −2,26%, esparsa +1,74%. Todos ficaram aquém do teto de +5%; há variabilidade entre pares, não alegamos ganho de velocidade. Os dados brutos de cronometria estão em `numeric_timing.json`.
