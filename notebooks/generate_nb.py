"""Generate the E-GraphSAGE Jupyter notebook."""
import json, os

def cell(src, ct="code"):
    return {"cell_type":ct,"metadata":{},"source":src.split("\n")  if ct=="markdown" else [src],"outputs":[],"execution_count":None} if ct=="code" else {"cell_type":ct,"metadata":{},"source":src.split("\n")}

cells = []

cells.append(cell("# 🔬 E-GraphSAGE: Zero-Day Cyberattack Prediction using GNN\n\n> **End-to-End Pipeline**: Data Loading → Cleaning → EDA → Graph Construction → E-GraphSAGE Training → Evaluation\n>\n> Uses all 4 datasets: **NF-BoT-IoT, NF-ToN-IoT, BoT-IoT, ToN-IoT**","markdown"))

cells.append(cell("## 1. Setup & Imports","markdown"))

cells.append(cell("""import sys, os, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), '..', 'backend')))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              confusion_matrix, classification_report, roc_curve, auc,
                              precision_recall_curve)
from sklearn.preprocessing import StandardScaler, LabelEncoder

sns.set_theme(style='darkgrid', palette='deep')
plt.rcParams.update({'figure.figsize':(12,6),'font.size':12,'figure.dpi':100})
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Setup complete!")"""))

cells.append(cell("## 2. Load All Datasets","markdown"))

cells.append(cell("""from app.config import DATASETS, DATA_DIR
from app.preprocessing.dataset_loader import load_dataset, get_numeric_feature_columns

DATASET_NAMES = list(DATASETS.keys())
print(f"Available datasets: {DATASET_NAMES}")
print(f"Data directory: {DATA_DIR}")

MAX_SAMPLES = 20000
raw_frames = {}
for name in DATASET_NAMES:
    try:
        df, cols = load_dataset(name, max_samples=MAX_SAMPLES)
        raw_frames[name] = (df, cols)
        print(f"\\n✅ {name}: {len(df)} rows, {len(df.columns)} cols")
        print(f"   Label col: {cols['label']}, Attack ratio: {df['label'].mean():.2%}")
    except Exception as e:
        print(f"\\n❌ {name}: {e}")

print(f"\\nTotal datasets loaded: {len(raw_frames)}")"""))

cells.append(cell("## 3. Data Cleaning & Preprocessing","markdown"))

cells.append(cell("""for name, (df, cols) in raw_frames.items():
    print(f"\\n{'='*60}")
    print(f"Dataset: {name.upper()}")
    print(f"{'='*60}")
    print(f"Shape: {df.shape}")
    print(f"\\nMissing values (top 10):")
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False).head(10)
    if len(missing) > 0:
        print(missing)
    else:
        print("  No missing values!")
    print(f"\\nDuplicate rows: {df.duplicated().sum()}")
    print(f"\\nData types:\\n{df.dtypes.value_counts()}")
    num_cols = get_numeric_feature_columns(df)
    print(f"\\nNumeric feature columns: {len(num_cols)}")
    print(f"Inf values: {np.isinf(df[num_cols].values).sum()}")"""))

cells.append(cell("## 4. Exploratory Data Analysis (EDA)","markdown"))

cells.append(cell("### 4.1 Class Distribution per Dataset","markdown"))

cells.append(cell("""fig, axes = plt.subplots(1, len(raw_frames), figsize=(5*len(raw_frames), 5))
if len(raw_frames) == 1:
    axes = [axes]

colors = ['#2ecc71', '#e74c3c']
for ax, (name, (df, _)) in zip(axes, raw_frames.items()):
    counts = df['label'].value_counts().sort_index()
    labels_map = {0: 'Benign', 1: 'Attack'}
    bars = ax.bar([labels_map.get(i,str(i)) for i in counts.index], counts.values, color=colors[:len(counts)])
    ax.set_title(f'{name}', fontsize=14, fontweight='bold')
    ax.set_ylabel('Count')
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f'{v:,}', ha='center', va='bottom', fontsize=10)
plt.suptitle('Class Distribution Across Datasets', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()"""))

cells.append(cell("### 4.2 Attack Type Distribution","markdown"))

cells.append(cell("""fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

for idx, (name, (df, _)) in enumerate(raw_frames.items()):
    if idx >= 4:
        break
    ax = axes[idx]
    if 'attack_type' in df.columns:
        top = df['attack_type'].value_counts().head(10)
        top.plot(kind='barh', ax=ax, color=sns.color_palette('viridis', len(top)))
        ax.set_title(f'{name} - Attack Types', fontweight='bold')
        ax.set_xlabel('Count')
    else:
        ax.text(0.5, 0.5, 'No attack_type column', transform=ax.transAxes, ha='center')
        ax.set_title(f'{name}', fontweight='bold')

plt.suptitle('Attack Type Distribution', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()"""))

cells.append(cell("### 4.3 Feature Correlation Heatmap","markdown"))

cells.append(cell("""name0 = list(raw_frames.keys())[0]
df0, _ = raw_frames[name0]
num_cols = get_numeric_feature_columns(df0)[:15]

if len(num_cols) >= 2:
    fig, ax = plt.subplots(figsize=(12, 10))
    corr = df0[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                square=True, ax=ax, cbar_kws={'shrink':0.8})
    ax.set_title(f'Feature Correlation Heatmap ({name0})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()"""))

cells.append(cell("### 4.4 Feature Distributions (Benign vs Attack)","markdown"))

cells.append(cell("""name0 = list(raw_frames.keys())[0]
df0, _ = raw_frames[name0]
num_cols = get_numeric_feature_columns(df0)[:6]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()
for i, col in enumerate(num_cols):
    if i >= 6: break
    ax = axes[i]
    for label, color, lbl in [(0,'#2ecc71','Benign'),(1,'#e74c3c','Attack')]:
        data = df0[df0['label']==label][col].dropna()
        data = data[np.isfinite(data)]
        if len(data) > 0:
            data.clip(lower=data.quantile(0.01), upper=data.quantile(0.99)).hist(
                ax=ax, bins=50, alpha=0.6, color=color, label=lbl)
    ax.set_title(col, fontweight='bold')
    ax.legend()
plt.suptitle(f'Feature Distributions: Benign vs Attack ({name0})', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()"""))

cells.append(cell("### 4.5 Dataset Size Comparison","markdown"))

cells.append(cell("""ds_info = []
for name, (df, _) in raw_frames.items():
    num_cols = get_numeric_feature_columns(df)
    ds_info.append({'Dataset':name, 'Samples':len(df), 'Features':len(num_cols),
                    'Attack%':f"{df['label'].mean():.1%}", 'Benign%':f"{(1-df['label'].mean()):.1%}"})

info_df = pd.DataFrame(ds_info)
print(info_df.to_string(index=False))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.bar(info_df['Dataset'], info_df['Samples'], color=sns.color_palette('Set2', len(info_df)))
ax1.set_title('Samples per Dataset', fontweight='bold')
ax1.set_ylabel('Count')
ax1.tick_params(axis='x', rotation=45)

attack_pcts = [float(x.strip('%'))/100 for x in info_df['Attack%']]
benign_pcts = [1-x for x in attack_pcts]
x = np.arange(len(info_df))
ax2.bar(x, benign_pcts, label='Benign', color='#2ecc71')
ax2.bar(x, attack_pcts, bottom=benign_pcts, label='Attack', color='#e74c3c')
ax2.set_xticks(x)
ax2.set_xticklabels(info_df['Dataset'], rotation=45)
ax2.set_title('Class Ratio per Dataset', fontweight='bold')
ax2.legend()
ax2.set_ylabel('Proportion')
plt.tight_layout()
plt.show()"""))

cells.append(cell("## 5. Graph Construction","markdown"))

cells.append(cell("""from app.preprocessing.graph_builder import build_graph_from_flows, create_train_test_split

graphs = {}
metas = {}

for name, (df, cols) in raw_frames.items():
    print(f"\\n{'='*50}")
    print(f"Building graph for: {name}")
    graph, meta = build_graph_from_flows(
        df, src_ip_col=cols['src_ip'], src_port_col=cols['src_port'],
        dst_ip_col=cols['dst_ip'], dst_port_col=cols['dst_port'],
        label_col=cols['label'], attack_type_col=cols.get('attack_type'),
        max_flows=MAX_SAMPLES, randomize_src_ip=False, binary_labels=True)
    graph = create_train_test_split(graph, test_ratio=0.2, seed=42)
    graphs[name] = graph
    metas[name] = meta
    print(f"  Nodes: {meta['num_nodes']:,}")
    print(f"  Edges: {meta['num_edges']:,}")
    print(f"  Node features dim: {graph.x.shape[1]}")
    print(f"  Edge features dim: {graph.edge_attr.shape[1]}")
    print(f"  Train edges: {graph.train_mask.sum().item():,}")
    print(f"  Test edges: {graph.test_mask.sum().item():,}")
    y = graph.y.numpy()
    print(f"  Label dist: Benign={np.sum(y==0):,}, Attack={np.sum(y==1):,}")"""))

cells.append(cell("### 5.1 Graph Statistics Visualization","markdown"))

cells.append(cell("""graph_stats = []
for name, meta in metas.items():
    graph_stats.append({'Dataset':name,'Nodes':meta['num_nodes'],'Edges':meta['num_edges'],'Features':meta['num_features']})

gdf = pd.DataFrame(graph_stats)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, col in enumerate(['Nodes','Edges','Features']):
    axes[i].bar(gdf['Dataset'], gdf[col], color=sns.color_palette('muted', len(gdf)))
    axes[i].set_title(f'{col} per Dataset', fontweight='bold')
    axes[i].tick_params(axis='x', rotation=45)
    for j, v in enumerate(gdf[col]):
        axes[i].text(j, v, f'{v:,}', ha='center', va='bottom', fontsize=9)
plt.suptitle('Graph Construction Summary', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()"""))

cells.append(cell("## 6. E-GraphSAGE Model Architecture","markdown"))

cells.append(cell("""from app.models.egraphsage import EGraphSAGE

# Show model architecture using first dataset
name0 = list(graphs.keys())[0]
g0 = graphs[name0]
demo_model = EGraphSAGE(
    node_feat_dim=g0.x.size(1), edge_feat_dim=g0.edge_attr.size(1),
    hidden_dim=256, num_classes=2, dropout=0.3, num_layers=3, use_batchnorm=True)
print(demo_model)
total_params = sum(p.numel() for p in demo_model.parameters())
trainable = sum(p.numel() for p in demo_model.parameters() if p.requires_grad)
print(f"\\nTotal parameters: {total_params:,}")
print(f"Trainable parameters: {trainable:,}")
del demo_model"""))

cells.append(cell("## 7. Training E-GraphSAGE on All Datasets","markdown"))

cells.append(cell("""from app.utils.metrics import compute_metrics, compute_balanced_class_weights
from sklearn.metrics import precision_recall_curve

def focal_loss(logits, targets, class_weights=None, gamma=2.0):
    log_probs = F.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    target_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    alpha = class_weights[targets] if class_weights is not None else 1.0
    loss = -alpha * ((1.0 - target_probs).pow(gamma)) * target_log_probs
    return loss.mean()

def find_best_threshold(y_true, probs_pos):
    precision, recall, thresholds = precision_recall_curve(y_true, probs_pos)
    if thresholds.size == 0:
        return 0.5
    f1s = (2*precision[:-1]*recall[:-1]) / (precision[:-1]+recall[:-1]+1e-12)
    return float(thresholds[np.argmax(f1s)])

def train_and_evaluate(name, graph, epochs=20, lr=0.001, hidden=256, layers=3, dropout=0.3):
    print(f"\\n{'='*70}")
    print(f"  Training E-GraphSAGE on: {name.upper()}")
    print(f"{'='*70}")

    model = EGraphSAGE(node_feat_dim=graph.x.size(1), edge_feat_dim=graph.edge_attr.size(1),
                        hidden_dim=hidden, num_classes=2, dropout=dropout,
                        num_layers=layers, use_batchnorm=True)

    y_train = graph.y[graph.train_mask].cpu().numpy()
    weights = compute_balanced_class_weights(y_train, attack_weight_floor=1.0, max_weight_ratio=10.0)
    weight_tensor = torch.ones(2)
    for cls, w in weights.items():
        if int(cls) < 2: weight_tensor[int(cls)] = float(w)
    print(f"Class weights: Benign={weight_tensor[0]:.4f}, Attack={weight_tensor[1]:.4f}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []

    for epoch in range(1, epochs+1):
        model.train()
        optimizer.zero_grad()
        logits = model(graph)
        loss = focal_loss(logits[graph.train_mask], graph.y[graph.train_mask], weight_tensor, gamma=2.0)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            all_logits = model(graph)
            train_acc = (all_logits[graph.train_mask].argmax(-1)==graph.y[graph.train_mask]).float().mean().item()
            test_probs = torch.softmax(all_logits[graph.test_mask], dim=-1)[:,1].cpu().numpy()
            test_true = graph.y[graph.test_mask].cpu().numpy()
            test_preds = (test_probs >= 0.5).astype(int)
            test_acc = accuracy_score(test_true, test_preds)
            test_f1 = f1_score(test_true, test_preds, zero_division=0)
            test_rec = recall_score(test_true, test_preds, zero_division=0)
            test_prec = precision_score(test_true, test_preds, zero_division=0)

        history.append({'epoch':epoch,'loss':loss.item(),'train_acc':train_acc,
                        'test_acc':test_acc,'test_f1':test_f1,'test_recall':test_rec,'test_prec':test_prec})
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d} | Loss: {loss.item():.4f} | TrainAcc: {train_acc:.4f} | TestAcc: {test_acc:.4f} | F1: {test_f1:.4f} | Recall: {test_rec:.4f}")

    # Threshold tuning
    model.eval()
    with torch.no_grad():
        final_logits = model(graph)
        train_probs = torch.softmax(final_logits[graph.train_mask], dim=-1)[:,1].cpu().numpy()
        train_labels = graph.y[graph.train_mask].cpu().numpy()
        best_thr = find_best_threshold(train_labels, train_probs)
        test_probs = torch.softmax(final_logits[graph.test_mask], dim=-1)[:,1].cpu().numpy()
        test_true = graph.y[graph.test_mask].cpu().numpy()

    final_preds = (test_probs >= best_thr).astype(int)
    metrics = compute_metrics(test_true, final_preds, labels=[0,1], label_names=['Benign','Attack'])
    print(f"\\n  Optimized Threshold: {best_thr:.4f}")
    print(f"  Final Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Final Precision: {metrics['precision']:.4f}")
    print(f"  Final Recall:    {metrics['recall']:.4f}")
    print(f"  Final F1-Score:  {metrics['f1_score']:.4f}")

    return model, history, metrics, best_thr, test_probs, test_true

all_results = {}
for name, graph in graphs.items():
    model, hist, metrics, thr, probs, true = train_and_evaluate(name, graph)
    all_results[name] = {'model':model,'history':hist,'metrics':metrics,'threshold':thr,'probs':probs,'true':true}

print("\\n\\n✅ Training complete for all datasets!")"""))

cells.append(cell("## 8. Training Curves","markdown"))

cells.append(cell("""fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

for idx, (name, res) in enumerate(all_results.items()):
    if idx >= 4: break
    ax = axes[idx]
    h = pd.DataFrame(res['history'])
    ax.plot(h['epoch'], h['loss'], 'b-', linewidth=2, label='Loss')
    ax2 = ax.twinx()
    ax2.plot(h['epoch'], h['test_f1'], 'r-', linewidth=2, label='Test F1')
    ax2.plot(h['epoch'], h['test_acc'], 'g--', linewidth=1.5, label='Test Acc')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss', color='b')
    ax2.set_ylabel('Score', color='r')
    ax.set_title(f'{name} - Training Progress', fontweight='bold')
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labels1+labels2, loc='center right')
plt.suptitle('E-GraphSAGE Training Curves', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()"""))

cells.append(cell("## 9. Confusion Matrices","markdown"))

cells.append(cell("""fig, axes = plt.subplots(1, len(all_results), figsize=(6*len(all_results), 5))
if len(all_results) == 1: axes = [axes]

for ax, (name, res) in zip(axes, all_results.items()):
    cm = np.array(res['metrics']['confusion_matrix'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Benign','Attack'], yticklabels=['Benign','Attack'])
    ax.set_title(f'{name}', fontweight='bold')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
plt.suptitle('Confusion Matrices', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()"""))

cells.append(cell("## 10. ROC Curves & PR Curves","markdown"))

cells.append(cell("""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
colors = sns.color_palette('husl', len(all_results))

for (name, res), color in zip(all_results.items(), colors):
    fpr, tpr, _ = roc_curve(res['true'], res['probs'])
    roc_auc = auc(fpr, tpr)
    ax1.plot(fpr, tpr, color=color, linewidth=2, label=f'{name} (AUC={roc_auc:.4f})')

    prec, rec, _ = precision_recall_curve(res['true'], res['probs'])
    pr_auc = auc(rec, prec)
    ax2.plot(rec, prec, color=color, linewidth=2, label=f'{name} (AUC={pr_auc:.4f})')

ax1.plot([0,1],[0,1],'k--',alpha=0.5)
ax1.set_xlabel('False Positive Rate'); ax1.set_ylabel('True Positive Rate')
ax1.set_title('ROC Curves', fontweight='bold'); ax1.legend()

ax2.set_xlabel('Recall'); ax2.set_ylabel('Precision')
ax2.set_title('Precision-Recall Curves', fontweight='bold'); ax2.legend()
plt.suptitle('E-GraphSAGE Performance Curves', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()"""))

cells.append(cell("## 11. Final Results Summary","markdown"))

cells.append(cell("""results_table = []
for name, res in all_results.items():
    m = res['metrics']
    results_table.append({
        'Dataset': name, 'Accuracy': f"{m['accuracy']:.4f}",
        'Precision': f"{m['precision']:.4f}", 'Recall': f"{m['recall']:.4f}",
        'F1-Score': f"{m['f1_score']:.4f}", 'Threshold': f"{res['threshold']:.4f}"
    })

results_df = pd.DataFrame(results_table)
print("\\n" + "="*80)
print("  E-GraphSAGE FINAL RESULTS - ALL DATASETS")
print("="*80)
print(results_df.to_string(index=False))
print("="*80)"""))

cells.append(cell("### 11.1 Metrics Comparison Bar Chart","markdown"))

cells.append(cell("""metrics_list = ['Accuracy','Precision','Recall','F1-Score']
fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(results_df))
width = 0.2
colors = ['#3498db','#2ecc71','#e74c3c','#f39c12']

for i, metric in enumerate(metrics_list):
    vals = [float(v) for v in results_df[metric]]
    bars = ax.bar(x + i*width, vals, width, label=metric, color=colors[i])
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                f'{v:.3f}', ha='center', va='bottom', fontsize=8)

ax.set_xlabel('Dataset')
ax.set_ylabel('Score')
ax.set_title('E-GraphSAGE Performance Comparison Across Datasets', fontsize=14, fontweight='bold')
ax.set_xticks(x + width*1.5)
ax.set_xticklabels(results_df['Dataset'])
ax.legend()
ax.set_ylim(0, 1.15)
plt.tight_layout()
plt.show()"""))

cells.append(cell("### 11.2 Classification Reports","markdown"))

cells.append(cell("""for name, res in all_results.items():
    print(f"\\n{'='*60}")
    print(f"Classification Report: {name.upper()}")
    print(f"{'='*60}")
    final_preds = (res['probs'] >= res['threshold']).astype(int)
    print(classification_report(res['true'], final_preds,
          target_names=['Benign','Attack'], zero_division=0))"""))

cells.append(cell("### 11.3 Radar Chart - Model Performance","markdown"))

cells.append(cell("""categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]
colors = sns.color_palette('husl', len(all_results))

for (name, res), color in zip(all_results.items(), colors):
    m = res['metrics']
    values = [m['accuracy'], m['precision'], m['recall'], m['f1_score']]
    values += values[:1]
    ax.plot(angles, values, 'o-', linewidth=2, color=color, label=name)
    ax.fill(angles, values, alpha=0.1, color=color)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=12)
ax.set_ylim(0, 1.1)
ax.set_title('E-GraphSAGE Performance Radar', fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
plt.tight_layout()
plt.show()

print("\\n🎯 Notebook execution complete!")"""))

nb = {"nbformat":4,"nbformat_minor":5,
      "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                   "language_info":{"name":"python","version":"3.10.0"}},
      "cells":cells}

out = os.path.join(os.path.dirname(__file__), "EGraphSAGE_Complete_Analysis.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print(f"Notebook saved to: {out}")
