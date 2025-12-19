import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, roc_curve, auc
from scipy import stats
import copy
from data_processing import load_data
from evobagging_methods import EvoBagging
import multiprocessing

# Configuração visual
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12})

def run_tracking_experiment(dataset_name, n_bags=60, n_iter=20):
    print(f"\n--- 🕵️ Rastreando Evolução: {dataset_name.upper()} ---")
    
    # 1. Carregar Dados
    X_train, X_test, y_train, y_test = load_data(dataset_name, test_size=0.2)
    
    # 2. Inicializar EvoBagging
    # Configuração padrão do artigo
    opt = EvoBagging(
        X_train, y_train, 
        n_select=0, n_new_bags=10, 
        max_initial_size=int(X_train.shape[0]), 
        n_crossover=int(n_bags*0.5), # Dinâmico
        n_mutation=5, mutation_size=int(X_train.shape[0]*0.05), size_coef=10000, 
        metric='accuracy', procs=1 # Processo único para facilitar rastreio e evitar erro no Mac
    )
    
    # Gerar População Inicial
    bags = {i: opt.gen_new_bag() for i in range(n_bags)}
    bags = opt.evaluate_bags(bags)
    
    # Listas para guardar o histórico
    history_fitness_mean = []
    history_majority_acc = []
    history_weighted_acc = []
    
    # --- LOOP EVOLUTIVO MANUAL ---
    for i in range(n_iter + 1):
        # A. Média de Fitness (Figura 6 do Artigo)
        payoffs = [b['payoff'] for b in bags.values()]
        mean_fitness = np.mean(payoffs)
        history_fitness_mean.append(mean_fitness)
        
        # B. Votação (Figura 12 do Artigo)
        # 1. Majoritária
        maj_acc = opt.voting_metric(X_test, y_test, bags)
        history_majority_acc.append(maj_acc)
        
        # 2. Ponderada (Weighted) - Baseada no fitness
        total_fitness = sum(payoffs)
        if total_fitness == 0: total_fitness = 1e-10 # Evitar div por zero
        weights = [p/total_fitness for p in payoffs]
        
        # Coletar predições de todos os bags
        all_preds = np.array([bag['clf'].predict(X_test) for bag in bags.values()])
        # Média ponderada das predições
        weighted_avg = np.average(all_preds, axis=0, weights=weights)
        weighted_pred = (weighted_avg >= 0.5).astype(int)
        wei_acc = accuracy_score(y_test, weighted_pred)
        history_weighted_acc.append(wei_acc)
        
        print(f"Iter {i}: Fitness={mean_fitness:.4f} | Maj Acc={maj_acc:.4f}")
        
        # Evoluir (exceto na última iteração)
        if i < n_iter:
            bags = opt.evobagging_optimization(bags)

    # --- C. DADOS PARA ROC CURVE (Figuras 4 e 5) ---
    all_probas = []
    for bag in bags.values():
        try:
            p = bag['clf'].predict_proba(X_test)[:, 1]
        except:
            p = bag['clf'].predict(X_test) # Fallback
        all_probas.append(p)
    
    y_score_ensemble = np.mean(all_probas, axis=0)
    
    return {
        'fitness': history_fitness_mean,
        'majority': history_majority_acc,
        'weighted': history_weighted_acc,
        'y_test': y_test,
        'y_score': y_score_ensemble
    }

def plot_evolution_graphs(data, dataset_name):
    iterations = range(len(data['fitness']))
    
    # GRÁFICO 1: Evolução da Aptidão
    plt.figure(figsize=(8, 5))
    plt.plot(iterations, data['fitness'], marker='o', linestyle='-', color='#2ecc71', linewidth=2)
    plt.title(f"Evolução da Aptidão Média - {dataset_name}")
    plt.xlabel("Geração")
    plt.ylabel("Fitness Médio da População")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"images/fitness/{dataset_name}_fitness_evolution.png", dpi=300)
    plt.close()
    
    # GRÁFICO 2: Votação
    plt.figure(figsize=(8, 5))
    plt.plot(iterations, data['majority'], label='Majoritária', marker='s', linestyle='-')
    plt.plot(iterations, data['weighted'], label='Ponderada', marker='^', linestyle='--')
    plt.title(f"Regra de Votação: Majoritária vs Ponderada - {dataset_name}")
    plt.xlabel("Geração")
    plt.ylabel("Acurácia no Teste")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"images/voting/{dataset_name}_voting_comparison.png", dpi=300)
    plt.close()
    
    # GRÁFICO 3: Curva ROC
    fpr, tpr, _ = roc_curve(data['y_test'], data['y_score'])
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 5))
    plt.plot(fpr, tpr, color='#e74c3c', lw=2, label=f'EvoBagging (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Taxa de Falsos Positivos (FPR)')
    plt.ylabel('Taxa de Verdadeiros Positivos (TPR)')
    plt.title(f"Curva ROC - {dataset_name}")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"images/{dataset_name}_roc_curve.png", dpi=300)
    plt.close()

# --- BLOCO DE EXECUÇÃO (AGORA COM OS 3 DATASETS) ---
if __name__ == "__main__":
    multiprocessing.freeze_support()
    
    datasets_to_plot = [
        ('pima', 60, 20),
        ('alzheimer', 100, 30),
        ('breast_cancer', 20, 20)  # <-- Adicionado e confirmado!
    ]

    for name, bags, iters in datasets_to_plot:
        results = run_tracking_experiment(name, n_bags=bags, n_iter=iters)
        plot_evolution_graphs(results, name.capitalize())

    print("\n✅ Gráficos gerados com sucesso nas pastas 'images', 'images/fitness' e 'images/voting'.")