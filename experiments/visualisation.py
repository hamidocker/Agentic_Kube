import os
import json
import collections
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configure publication typography and resolution
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['legend.title_fontsize'] = 11

PALETTE = {
    'Default_Scheduler': '#4A5568',      # Slate Grey
    'Single-Agent_PPO': '#3182CE',       # Blue
    'MAPPO_SOTA': '#319795',             # Teal
    'NSGA-II_Upper_Bound': '#DD6B20',    # Amber
    'Agentic-Kube_MARL': '#38A169'      # Emerald Green
}

SCHED_ORDER = ['Default_Scheduler', 'Single-Agent_PPO', 'MAPPO_SOTA', 'NSGA-II_Upper_Bound', 'Agentic-Kube_MARL']
SCHED_LABELS = {
    'Default_Scheduler': 'Default K8s',
    'Single-Agent_PPO': 'Single PPO',
    'MAPPO_SOTA': 'MAPPO (SOTA)',
    'NSGA-II_Upper_Bound': 'NSGA-II (Bound)',
    'Agentic-Kube_MARL': 'Agentic-Kube (Ours)'
}

SCENARIO_LABELS = {
    'Alibaba_Trace': 'Alibaba Trace\n(Heterogeneous)',
    'Diurnal_Microservices': 'Diurnal Pattern\n(Sinusoidal Poisson)',
    'Flash_Crowd_Bursts': 'Flash Crowd\n(Pareto Spikes)'
}

# 1. Load data
df = pd.read_csv('journal_comprehensive_benchmark_results.csv')

# 2. Build clean mapped dataframe
df_clean = df.copy()
df_clean['Scheduler_Label'] = df_clean['Scheduler'].map(SCHED_LABELS)
df_clean['Scenario_Label'] = df_clean['Scenario'].map(SCENARIO_LABELS)
df_clean['Makespan_s'] = df_clean['Makespan_ms'] / 1000.0

sched_label_order = [SCHED_LABELS[s] for s in SCHED_ORDER]
palette_clean = {SCHED_LABELS[k]: v for k, v in PALETTE.items()}

output_dir = 'paper_figures_800dpi'
os.makedirs(output_dir, exist_ok=True)

# --- PLOT 1: Pareto Tradeoff ---
fig, ax = plt.subplots(figsize=(8, 6))
pareto_data = df.groupby('Scheduler').agg({
    'Spot_Ratio_Pct': 'mean',
    'Collision_Rate_Pct': 'mean',
    'Makespan_ms': lambda x: x.mean() / 1000.0
}).loc[SCHED_ORDER]
pareto_data['FT_Index'] = 100.0 - pareto_data['Collision_Rate_Pct']

for sched in SCHED_ORDER:
    row = pareto_data.loc[sched]
    ax.scatter(
        row['Spot_Ratio_Pct'], row['FT_Index'],
        s=(35 - row['Makespan_ms']) * 35,
        color=PALETTE[sched], alpha=0.85, edgecolors='black', linewidth=1.5,
        label=f"{SCHED_LABELS[sched]} ({row['Makespan_ms']:.1f}s)"
    )
    ax.annotate(SCHED_LABELS[sched], (row['Spot_Ratio_Pct'] + 0.3, row['FT_Index'] - 0.2),
                fontsize=10, fontweight='bold')

ax.set_title('Tri-Objective Pareto Tradeoff: Cost vs. Fault Tolerance vs. Makespan', pad=15)
ax.set_xlabel(r'Spot Instance Ratio (%) [Cost Efficiency $\rightarrow$ Higher is Better]')
ax.set_ylabel(r'Fault Tolerance Index (100 - Collision Rate %) [$\rightarrow$ Higher is Better]')
ax.grid(True, linestyle='--', alpha=0.6)
ax.set_xlim(58, 64.5)
ax.set_ylim(88, 96)
ax.legend(title=r'Scheduler (Bubble Size $\propto$ Fast Makespan)', loc='lower left')
plt.tight_layout()
plt.savefig(f"{output_dir}/plot_01_pareto_tradeoff.png", dpi=800)
plt.close()

# --- PLOT 2: Radar Profile ---
categories = ['Fault Tolerance\n(1 - Collision)', 'Cost Opt\n(Spot Ratio)', 'Makespan Speed\n(1 / Makespan)', 
              'Decision Latency\n(1 / Latency)', 'Load Balance\n(1 / Imbalance)', 'Resource Util\n(CPU Reserved)']
N = len(categories)
radar_raw = df.groupby('Scheduler').agg({
    'Collision_Rate_Pct': 'mean', 'Spot_Ratio_Pct': 'mean', 'Makespan_ms': 'mean',
    'Mean_Latency_ms': 'mean', 'CPU_Imbalance_Variance': 'mean', 'CPU_Reserved_Cores': 'mean'
}).loc[SCHED_ORDER]

def min_max_norm(series, invert=False):
    res = (series - series.min()) / (series.max() - series.min())
    return 0.3 + 0.7 * (1.0 - res if invert else res)

radar_df = pd.DataFrame(index=SCHED_ORDER)
radar_df['FT'] = min_max_norm(radar_raw['Collision_Rate_Pct'], invert=True)
radar_df['Cost'] = min_max_norm(radar_raw['Spot_Ratio_Pct'], invert=False)
radar_df['Makespan'] = min_max_norm(radar_raw['Makespan_ms'], invert=True)
radar_df['Latency'] = min_max_norm(radar_raw['Mean_Latency_ms'], invert=True)
radar_df['Balancing'] = min_max_norm(radar_raw['CPU_Imbalance_Variance'], invert=True)
radar_df['Util'] = min_max_norm(radar_raw['CPU_Reserved_Cores'], invert=False)

angles = [n / float(N) * 2 * np.pi for n in range(N)] + [0]
fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
plt.xticks(angles[:-1], categories, color='#2D3748', size=10, weight='bold')
plt.yticks([0.4, 0.6, 0.8, 1.0], ["0.4", "0.6", "0.8", "1.0"], color="grey", size=8)
plt.ylim(0.2, 1.05)

for sched in SCHED_ORDER:
    values = radar_df.loc[sched].tolist() + [radar_df.loc[sched].tolist()[0]]
    ax.plot(angles, values, linewidth=2.5 if sched == 'Agentic-Kube_MARL' else 1.5,
            label=SCHED_LABELS[sched], color=PALETTE[sched])
    ax.fill(angles, values, color=PALETTE[sched], alpha=0.2 if sched == 'Agentic-Kube_MARL' else 0.04)

ax.set_title('Multi-Objective Architectural Radar Profile', pad=25)
ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1))
plt.tight_layout()
plt.savefig(f"{output_dir}/plot_02_radar_profile.png", dpi=800)
plt.close()

# --- PLOT 3: Heatmap ---
node_matrix = collections.defaultdict(lambda: collections.defaultdict(float))
for _, row in df.iterrows():
    for node, count in json.loads(row['Node_Distribution_JSON']).items():
        node_matrix[row['Scheduler']][node] += count
node_df = (pd.DataFrame(node_matrix).fillna(0.0) / 9.0)[SCHED_ORDER]
node_df.columns = [SCHED_LABELS[s] for s in SCHED_ORDER]
node_df.index = [f"Spot-Node-{n[-4:]} [Spot Pool]" if 'spot-pool' in n else f"Default-Node-{n[-4:]} [On-Demand]" for n in node_df.index]
node_df = node_df.sort_index()

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(node_df, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=1.0, linecolor='white',
            cbar_kws={'label': 'Mean Allocated Tasks per Run'}, ax=ax)
ax.set_title('Physical Cluster Load Balancing & Pool Specialisation Heatmap', pad=15)
plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig(f"{output_dir}/plot_03_node_allocation_heatmap.png", dpi=800)
plt.close()

# --- PLOT 4: ECDF Latency ---
fig, ax = plt.subplots(figsize=(8.5, 5.5))
for sched in SCHED_ORDER:
    all_lats = [lat for _, row in df[df['Scheduler'] == sched].iterrows() for lat in json.loads(row['Raw_Latencies_JSON'])]
    sorted_lats = np.sort(all_lats)
    cdf = np.arange(1, len(sorted_lats) + 1) / len(sorted_lats)
    ax.plot(sorted_lats, cdf, label=f"{SCHED_LABELS[sched]} (Median: {np.median(sorted_lats):.0f} ms)",
            color=PALETTE[sched], linewidth=2.5 if sched == 'Agentic-Kube_MARL' else 1.8)
ax.set_xscale('log')
ax.set_title('Empirical CDF (ECDF) of End-to-End Scheduling Latency', pad=15)
ax.set_xlabel('Decision Latency (ms) [Log Scale]')
ax.set_ylabel(r'Cumulative Probability $P(X \leq x)$')
ax.grid(True, which="both", ls="--", alpha=0.5)
ax.axvline(x=2000, color='red', linestyle=':', label='K8s Extender Timeout (2000 ms)')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig(f"{output_dir}/plot_04_latency_ecdf.png", dpi=800)
plt.close()

# --- PLOTS 5-8: Core Bar Visualisations ---
metrics_config = [
    ('Collision_Rate_Pct', 'Anti-Affinity Collision Rate (%) [Lower is Better]', 'plot_05_collision_rate.png', None),
    ('Spot_Ratio_Pct', 'Spot Instance Allocation Ratio (%) [Higher is Better]', 'plot_06_spot_ratio.png', 62.5),
    ('Makespan_s', 'Total Scheduling Makespan (s) [Lower is Better]', 'plot_07_makespan.png', None),
    ('CPU_Imbalance_Variance', r'Inter-Node CPU Allocation Variance ($\sigma^2$) [Lower is Better]', 'plot_08_cpu_imbalance_variance.png', None)
]

for col, title, fname, ref_line in metrics_config:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.barplot(data=df_clean, x='Scenario_Label', y=col, hue='Scheduler_Label',
                hue_order=sched_label_order, palette=palette_clean, errorbar='sd', capsize=0.08,
                edgecolor='black', linewidth=1.0, ax=ax)
    ax.set_title(title, pad=15)
    ax.set_xlabel('')
    ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    if ref_line:
        ax.axhline(y=ref_line, color='gray', linestyle=':', label=f'Spot Cluster Share ({ref_line}%)')
    ax.legend(title='Scheduler Architecture')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{fname}", dpi=800)
    plt.close()

# --- PLOT 9: Latency Bar Log Scale ---
fig, ax = plt.subplots(figsize=(9, 5.5))
sns.barplot(data=df_clean, x='Scenario_Label', y='Mean_Latency_ms', hue='Scheduler_Label',
            hue_order=sched_label_order, palette=palette_clean, errorbar='sd', capsize=0.08,
            edgecolor='black', linewidth=1.0, ax=ax)
ax.set_yscale('log')
ax.set_title('Mean Scheduling Decision Latency (ms) [Log Scale]', pad=15)
ax.set_xlabel('')
ax.set_ylabel('Latency (ms) [Log Scale]')
ax.grid(True, which="both", axis='y', linestyle='--', alpha=0.5)
ax.legend(title='Scheduler Architecture', loc='upper right')
plt.tight_layout()
plt.savefig(f"{output_dir}/plot_09_decision_latency_log.png", dpi=800)
plt.close()

# --- PLOT 10: Resource Envelope ---
fig, ax = plt.subplots(figsize=(8.5, 6))
for sched in SCHED_ORDER:
    sub = df_clean[df_clean['Scheduler'] == sched]
    ax.scatter(sub['CPU_Reserved_Cores'], sub['Memory_Reserved_MiB'] / 1024.0, s=120,
               color=PALETTE[sched], label=SCHED_LABELS[sched], edgecolors='black', alpha=0.85)
ax.set_title('Cluster Resource Reservation Envelope (CPU vs. Memory)', pad=15)
ax.set_xlabel('Total Allocated CPU Capacity (Cores)')
ax.set_ylabel('Total Allocated Memory Capacity (GiB)')
ax.axvline(x=24.0, color='gray', linestyle=':', label='Cluster Allocatable CPU (~24 Cores)')
ax.axhline(y=100.0, color='gray', linestyle='--', label='Cluster Allocatable RAM (~100 GiB)')
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig(f"{output_dir}/plot_10_resource_envelope.png", dpi=800)
plt.close()

# --- PLOT 11: Iteration Robustness ---
fig, ax = plt.subplots(figsize=(9, 5.5))
sns.lineplot(data=df_clean, x='Iteration', y='Collision_Rate_Pct', hue='Scheduler_Label',
             hue_order=sched_label_order, palette=palette_clean, marker='o', markersize=8,
             linewidth=2.2, ax=ax)
ax.set_title('Algorithm Stability & Anti-Affinity Collision Variance Across Repetitions', pad=15)
ax.set_xlabel('Benchmark Iteration (Independent Experimental Execution)')
ax.set_ylabel('Anti-Affinity Collision Rate (%)')
ax.set_xticks([1, 2, 3])
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(title='Scheduler Architecture', loc='upper right')
plt.tight_layout()
plt.savefig(f"{output_dir}/plot_11_iteration_robustness.png", dpi=800)
plt.close()

# --- PLOT 12: Integrated Master Composite ---
fig, axes = plt.subplots(2, 2, figsize=(15, 11))
panels = [
    ('Collision_Rate_Pct', '(a) Anti-Affinity Collision Rate (%) [Lower is Better]', axes[0, 0], False),
    ('Makespan_s', '(b) Total Scheduling Makespan (s) [Lower is Better]', axes[0, 1], False),
    ('Mean_Latency_ms', '(c) Decision Latency (ms) [Log Scale, Lower is Better]', axes[1, 0], True),
    ('Spot_Ratio_Pct', '(d) Spot Instance Allocation Ratio (%) [Higher is Better]', axes[1, 1], False)
]

for col, title, ax, is_log in panels:
    sns.barplot(data=df_clean, x='Scenario_Label', y=col, hue='Scheduler_Label',
                hue_order=sched_label_order, palette=palette_clean, errorbar='sd', capsize=0.06,
                edgecolor='black', linewidth=0.8, ax=ax)
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel('')
    ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    if is_log:
        ax.set_yscale('log')
    if ax != axes[0, 0]:
        ax.get_legend().remove()
    else:
        ax.legend(title='Scheduler', loc='upper right', fontsize=9)

plt.tight_layout()
plt.savefig(f"{output_dir}/plot_12_master_summary_matrix.png", dpi=800)
plt.close()
print("All 12 high-resolution figures generated successfully in folder 'paper_figures_800dpi'.")