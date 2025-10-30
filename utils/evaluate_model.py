import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

class ModelEvaluatorLite:
    def __init__(self,
                 y_train, y_train_pred,
                 y_val=None, y_val_pred=None,
                 y_oot=None, y_oot_pred=None):
        """
        输入各数据集的真实标签和预测概率
        """
        self.y_train = y_train
        self.y_val = y_val
        self.y_oot = y_oot
        self.y_train_pred = y_train_pred
        self.y_val_pred = y_val_pred
        self.y_oot_pred = y_oot_pred
        
        self.edges = None
        self.scores = {}
        self.stats = {}
    
    def calc_auc_ks(self, y, p):
        auc = roc_auc_score(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        ks = np.max(np.abs(tpr - fpr))
        return auc, ks
    
    def build_bin_edges(self, n_bins=10):
        quantiles = np.linspace(0, 1, n_bins + 1)
        edges = np.unique(np.quantile(self.y_train_pred, quantiles))
        edges[0], edges[-1] = 0.0, 1.0
        if len(edges) - 1 < n_bins:
            edges = np.linspace(0, 1, n_bins + 1)
        self.edges = edges
    
    def apply_bins(self, probs, n_bins=10):
        labels = list(range(1, n_bins + 1))
        cat = pd.cut(probs, bins=self.edges, labels=labels, include_lowest=True, duplicates='drop')
        cat = cat.astype('object')
        return cat
    
    def calc_bin_stats(self, y, probs, n_bins=10):
        df = pd.DataFrame({'y': y, 'p': probs})
        df['bin'] = self.apply_bins(df['p'], n_bins)
        
        agg = df.groupby('bin')['y'].agg(['count','sum']).reset_index().rename(columns={'sum':'bad'})
        agg['bad_rate'] = agg['bad'] / agg['count']
        total_bad = agg['bad'].sum()
        total_cnt = agg['count'].sum()
        overall_bad_rate = total_bad / total_cnt
        
        agg = agg.sort_values('bin', ascending=False).reset_index(drop=True)
        agg['cum_bad'] = agg['bad'].cumsum()
        agg['cum_pop'] = agg['count'].cumsum()
        agg['cum_bad_rate'] = agg['cum_bad'] / total_bad
        agg['cum_pop_rate'] = agg['cum_pop'] / total_cnt
        agg['lift'] = agg['bad_rate'] / (overall_bad_rate + 1e-9)
        return agg
    
    def plot_compare_bins(self, df1, df2, name1='Train', name2='Validation'):
        x = np.arange(1, len(df1) + 1)
        fig, axes = plt.subplots(1, 3, figsize=(18,4))
        # 坏率
        axes[0].plot(x, df1['bad_rate'], marker='o', label=name1)
        axes[0].plot(x, df2['bad_rate'], marker='o', label=name2)
        axes[0].set_title('Bad Rate by Bin')
        axes[0].legend(); axes[0].grid(True)
        
        # 累计坏率
        axes[1].plot(df1['cum_pop_rate'], df1['cum_bad_rate'], marker='o', label=name1)
        axes[1].plot(df2['cum_pop_rate'], df2['cum_bad_rate'], marker='o', label=name2)
        axes[1].plot([0,1],[0,1],'--',color='gray')
        axes[1].set_title('Cumulative Bad Rate')
        axes[1].legend(); axes[1].grid(True)
        
        # 提升度
        axes[2].plot(x, df1['lift'], marker='o', label=name1)
        axes[2].plot(x, df2['lift'], marker='o', label=name2)
        axes[2].set_title('Lift by Bin')
        axes[2].legend(); axes[2].grid(True)
        
        plt.tight_layout()
        plt.show()
    
    # ===== 统一评估入口 =====
    def evaluate(self, n_bins=10, plot=True):
        print("=== 1️⃣ 计算AUC & KS ===")
        self.scores['train'] = self.calc_auc_ks(self.y_train, self.y_train_pred)
        print(f"Train: AUC={self.scores['train'][0]:.4f}, KS={self.scores['train'][1]:.4f}")
        if self.y_val is not None:
            self.scores['val'] = self.calc_auc_ks(self.y_val, self.y_val_pred)
            print(f"Val:   AUC={self.scores['val'][0]:.4f}, KS={self.scores['val'][1]:.4f}")
        if self.y_oot is not None:
            self.scores['oot'] = self.calc_auc_ks(self.y_oot, self.y_oot_pred)
            print(f"OOT:   AUC={self.scores['oot'][0]:.4f}, KS={self.scores['oot'][1]:.4f}")
        
        print("\n=== 2️⃣ 构建分箱并计算分布 ===")
        self.build_bin_edges(n_bins)
        self.stats['train'] = self.calc_bin_stats(self.y_train, self.y_train_pred, n_bins)
        if self.y_val is not None:
            self.stats['val'] = self.calc_bin_stats(self.y_val, self.y_val_pred, n_bins)
        if self.y_oot is not None:
            self.stats['oot'] = self.calc_bin_stats(self.y_oot, self.y_oot_pred, n_bins)
        
        if plot:
            if 'val' in self.stats:
                self.plot_compare_bins(self.stats['train'], self.stats['val'], 'Train', 'Validation')
            if 'oot' in self.stats:
                self.plot_compare_bins(self.stats['train'], self.stats['oot'], 'Train', 'OOT')
        
        return self.scores, self.stats
