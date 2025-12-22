EvoBagging - Reimplementação e Extensões (TCC)
===============================================

Implementação do algoritmo EvoBagging para predição da Doença de Alzheimer, focado em reduzir o viés (bias) de modelos tradicionais em dados de saúde complexos

Autoria
-------
**Autor:** Luiz Aparecido Joana  
**Orientadora:** Profa. Dra. Debora Maria Rossi de Medeiros  
**Instituição:** Universidade Federal do ABC (UFABC) - Bacharelado em Ciência da Computação  

- Adaptação do pipeline de multiprocessamento para compatibilidade com **macOS/Apple Silicon (M1/M2)** (uso seguro de `spawn` e proteção de entry point).

Este repositório contém uma reimplementação do **EvoBagging** para fins acadêmicos (TCC), com ajustes de reprodutibilidade, baselines estendidos e suporte a um novo dataset.

Referência original
-------------------
Ngo, G., Beard, R., & Chandra, R. (2022). *Evolutionary bagging for ensemble learning*. Neurocomputing, 510, 1-14.  
Repositório original: https://github.com/sydney-machine-learning/evolutionary-bagging

Principais contribuições desta versão
-------------------------------------
- Correção do `voting_metric` para compatibilidade com SciPy/`accuracy_score` (uso de `axis=0` em `stats.mode`).
- `exp0_main_uci.py` imprime média e desvio padrão das execuções do EvoBagging.
- Baselines reescritos com múltiplas execuções (`--runs`), inclusão de Gradient Boosting e XGBoost compatível.
- Suporte ao dataset Alzheimer: loader dedicado e configuração em `configs.yml`.
- Uso de `requirements.txt` mínimo (pip) para instalação portátil.

Requisitos
----------
- Python 3.8+  
- Pacotes do `requirements.txt` (raiz do projeto):  
  `numpy pandas scikit-learn scipy matplotlib seaborn tqdm xgboost pyyaml joblib`

Instalação
----------
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # use o requirements mínimo na raiz
mkdir -p images/fitness images/voting
```

Como executar
-------------
### Baselines (30 execuções por modelo)
```bash
cd evolutionary-bagging
python baselines.py --dataset_name pima --test_size 0.2 --metric accuracy --n_bags 60 --runs 30
```
Use `dataset_name` e `n_bags` conforme `configs.yml` (ex.: `breast_cancer` com `n_bags 20`, `alzheimer` com `n_bags 80`).
Exemplo Alzheimer:
```bash
python baselines.py --dataset_name alzheimer --test_size 0.2 --metric accuracy --n_bags 80 --runs 30
```

### EvoBagging (parâmetros do paper para Pima)
```bash
cd evolutionary-bagging
python exp0_main_uci.py --dataset_name pima --test_size 0.2 --n_exp 30 \
    --metric accuracy --n_bags 60 --n_iter 15 --n_select 0 \
    --n_new_bags 10 --n_mutation 5 --mutation_rate 0.05 --size_coef 10000 \
    --voting majority --procs 4
```
Altere `dataset_name` e hiperparâmetros conforme `configs.yml` (para Alzheimer: `n_bags 80`, `n_iter 20`, `n_new_bags 12`, `n_mutation 6`, `size_coef 10000`).

Notas
-----
- Use apenas o `requirements.txt` da raiz (mínimo).  
- Os gráficos são salvos em `images/fitness/` (e `images/voting/` se `--voting weighted`).  
- As médias/desvios do EvoBagging são impressas ao final da execução no terminal.  

