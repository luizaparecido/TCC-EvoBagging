import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Configuração estética
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})

# --- DADOS DOS SEUS RESULTADOS (MAC M1) ---
data = {
    'Dataset': [],
    'Modelo': [],
    'Acurácia': [],
    'Std': []
}

# 1. PIMA (Foco: Estabilidade)
# EvoBagging empatou na média, mas ganhou no desvio padrão (0.90 vs 1.18)
dataset = 'Pima (Diabetes)'
data['Dataset'].extend([dataset]*6)
data['Modelo'].extend(['EvoBagging', 'Bagging', 'Random Forest', 'Gradient Boosting', 'Extra Trees', 'XGBoost'])
data['Acurácia'].extend([75.11, 75.11, 74.91, 74.03, 73.29, 70.78])
data['Std'].extend([0.90, 1.18, 1.44, 0.00, 1.84, 0.00])

# 2. BREAST CANCER (Foco: Quebra de Recorde)
# EvoBagging foi o único Bagging a passar de 96%
dataset = 'Breast Cancer'
data['Dataset'].extend([dataset]*5)
data['Modelo'].extend(['EvoBagging', 'Bagging', 'Random Forest', 'Gradient Boosting', 'XGBoost'])
data['Acurácia'].extend([96.17, 95.91, 95.85, 97.34, 97.37])
data['Std'].extend([0.83, 0.86, 1.04, 0.15, 0.00])

# 3. ALZHEIMER (Foco: Vitória Total)
# EvoBagging venceu todo mundo
dataset = 'Alzheimer'
data['Dataset'].extend([dataset]*5)
data['Modelo'].extend(['EvoBagging', 'Bagging', 'XGBoost', 'Gradient Boosting', 'Random Forest'])
data['Acurácia'].extend([93.57, 93.47, 93.02, 92.98, 92.65])
data['Std'].extend([0.21, 0.20, 0.00, 0.14, 0.48])

df = pd.DataFrame(data)

# --- FUNÇÃO DE PLOTAGEM ---
def plot_results(dataset_name, output_file):
    subset = df[df['Dataset'] == dataset_name].sort_values(by='Acurácia', ascending=False)
    
    plt.figure(figsize=(10, 6))
    
    # Cores: Destacar o EvoBagging
    colors = ['#2ecc71' if x == 'EvoBagging' else '#95a5a6' for x in subset['Modelo']]
    
    # Gráfico de Barras
    ax = sns.barplot(x='Acurácia', y='Modelo', data=subset, palette=colors, edgecolor='black')
    
    # Adicionar Barras de Erro (Desvio Padrão) manualmente
    # O Seaborn faz isso automático com dados brutos, mas aqui temos médias, então usamos errorbar
    plt.errorbar(x=subset['Acurácia'], y=range(len(subset)), 
                 xerr=subset['Std'], fmt='none', c='black', capsize=5)
    
    # Adicionar textos
    for i, v in enumerate(subset['Acurácia']):
        ax.text(v + 0.1, i, f"{v:.2f}%", color='black', fontweight='bold', va='center')

    plt.title(f"Performance no Dataset: {dataset_name}", fontweight='bold')
    plt.xlabel("Acurácia Média (%)")
    plt.ylabel("")
    
    # Ajustar zoom do eixo X para mostrar melhor as diferenças
    min_val = subset['Acurácia'].min()
    max_val = subset['Acurácia'].max()
    plt.xlim(min_val - 2, max_val + 1)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    print(f"✅ Gráfico salvo: {output_file}")
    plt.close()

# --- GERAR OS 3 GRÁFICOS ---
plot_results('Pima (Diabetes)', 'grafico_pima.png')
plot_results('Breast Cancer', 'grafico_breast.png')
plot_results('Alzheimer', 'grafico_alzheimer.png')

print("\n🚀 Todos os gráficos foram gerados com sucesso!")