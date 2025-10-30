import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from typing import Optional, List, Dict
from matplotlib.ticker import PercentFormatter
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# --- 核心修正点 1: 全局设置中文字体 ---
# 将字体设置放在类定义之外，作为脚本的全局配置
try:
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 'SimHei' 是常用的黑体
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题
    print("绘图已设置为'SimHei'字体以支持中文显示。")
except:
    print("警告: 未在本机找到 'SimHei' 字体，中文标签可能无法正常显示。")

class NumericFeatureVisualizer:
    def __init__(self, 
                 max_n_bins: int = 5, 
                 min_bin_size: float = 0.05):
        if max_n_bins < 2:
            raise ValueError("max_n_bins 必须至少为 2。")
        self.max_n_bins = max_n_bins
        self.min_bin_size = min_bin_size
        self.variables_to_plot: List[str] = []
        self.binning_rules: Dict[str, List[float]] = {}
        self.train_binning_tables: Dict[str, pd.DataFrame] = {}
        self.oot_binning_tables: Dict[str, pd.DataFrame] = {}

    def fit_and_plot(self, 
                     X_train: pd.DataFrame, y_train: pd.Series,
                     X_oot: pd.DataFrame, y_oot: pd.Series,
                     numerical_vars: List[str]):
        print("--- 步骤 1: 正在使用 CART 树在训练集上拟合分箱规则 ---")
        self.fit(X_train, y_train, X_oot, y_oot, numerical_vars)
        
        print("\n--- 步骤 2: 正在绘制训练集与OOT集的分布对比图 ---")
        self.plot_distributions()

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, 
            X_oot: pd.DataFrame, y_oot: pd.Series,
            numerical_vars: List[str]):
        self.variables_to_plot = numerical_vars
        target_name = y_train.name if y_train.name is not None else 'default'
        
        for var_name in self.variables_to_plot:
            if var_name not in X_train.columns:
                print(f"**警告**: 变量 '{var_name}' 在 X_train 中未找到，已跳过。")
                continue
            print(f"正在处理变量: '{var_name}'...")
            
            train_table, oot_table = self._fit_and_transform_all(
                X_train[[var_name]], y_train,
                X_oot[[var_name]], y_oot,
                var_name, target_name
            )
            
            self.train_binning_tables[var_name] = train_table
            self.oot_binning_tables[var_name] = oot_table

        return self

    def _fit_and_transform_all(self, X_train: pd.DataFrame, y_train: pd.Series, 
                               X_oot: pd.DataFrame, y_oot: pd.Series,
                               var_name: str, target_name: str):
        """
        核心函数：拟合树，提取切点，并对 Train 和 OOT 进行分箱和统计。
        """
        # --- 1. 准备训练数据并拟合树 (仍然需要在非缺失值上训练) ---
        train_data = pd.concat([X_train, y_train.rename(target_name)], axis=1)
        train_data_no_missing = train_data[train_data[var_name].notna()]

        min_samples_leaf = int(self.min_bin_size * len(train_data_no_missing))
        if min_samples_leaf == 0 and len(train_data_no_missing) > 0:
            min_samples_leaf = 1
            
        tree = DecisionTreeClassifier(
            max_leaf_nodes=self.max_n_bins,
            min_samples_leaf=min_samples_leaf,
            criterion='gini'
        )
        if not train_data_no_missing.empty:
            tree.fit(train_data_no_missing[[var_name]], train_data_no_missing[target_name])
        
        # --- 2. 提取分箱切点 ---
        tree_structure = tree.tree_
        split_thresholds = tree_structure.threshold[tree_structure.feature >= 0]
        unique_splits = sorted(list(set(split_thresholds)))
        self.binning_rules[var_name] = [-np.inf] + unique_splits + [np.inf]

        # --- 3. 定义一个可复用的分箱和统计函数 (根据你的新逻辑重写) ---
        def create_table(df: pd.DataFrame, bins: List[float]):
            # 步骤 1: 对整个 Series (包括 NaN) 进行分箱
            df['Bin'] = pd.cut(df[var_name], bins=bins)
            
            # 步骤 2: 使用 dropna=False 来将 NaN 作为一个分组
            summary = df.groupby('Bin', dropna=False)[target_name].agg(['count', 'sum']).reset_index()
            
            summary['Bin'] = summary['Bin'].astype(object).fillna('Missing')
            
            # 计算比例和坏账率
            summary.rename(columns={'count': 'Count', 'sum': 'Event'}, inplace=True)
            total_count = len(df)
            summary['Proportion'] = summary['Count'] / total_count if total_count > 0 else 0
            summary['Bad Rate'] = summary['Event'] / summary['Count']
            summary.fillna({'Bad Rate': 0}, inplace=True)
            
            # 将 Interval 对象转换为字符串以便绘图
            summary['Bin'] = summary['Bin'].astype(str)
            
            return summary[['Bin', 'Proportion', 'Bad Rate']]

        # --- 4. 分别为 Train 和 OOT 生成分箱表 ---
        oot_data = pd.concat([X_oot, y_oot.rename(target_name)], axis=1)
        
        final_train_table = create_table(train_data.copy(), self.binning_rules[var_name])
        final_oot_table = create_table(oot_data.copy(), self.binning_rules[var_name])
        
        return final_train_table, final_oot_table

    def _plot_single_distribution(self, ax: plt.Axes, binning_table: pd.DataFrame, title: str):
        """内部绘图函数，现在使用正确的列名"""
        bin_order = binning_table['Bin'].tolist()
        
        sns.barplot(data=binning_table, x='Bin', y='Proportion', ax=ax, color='skyblue', order=bin_order)
        ax.set_ylabel('Proportion (样本比例)', color='skyblue', fontsize=12)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.tick_params(axis='y', labelcolor='skyblue')
        ax.set_xlabel('Bins (分箱)', fontsize=12)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        ax.set_title(title, fontsize=14)

        ax2 = ax.twinx()
        sns.lineplot(data=binning_table, x='Bin', y='Bad Rate', ax=ax2, 
                     color='red', marker='o', sort=False, errorbar=None)
        ax2.set_ylabel('Bad Rate (坏账率)', color='red', fontsize=12)
        ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax2.tick_params(axis='y', labelcolor='red')
        
        min_rate = binning_table['Bad Rate'].min()
        max_rate = binning_table['Bad Rate'].max()
        padding = (max_rate - min_rate) * 0.1 if (max_rate - min_rate) > 0 else 0.05
        ax2.set_ylim(max(0, min_rate - padding), min(1, max_rate + padding))

    def plot_distributions(self):
        n_vars = len(self.variables_to_plot)
        if n_vars == 0:
            print("没有可供绘图的变量。")
            return

        fig, axes = plt.subplots(n_vars, 2, figsize=(18, n_vars * 6.5), squeeze=False)
        fig.suptitle("特征分布对比 (CART分箱): Train vs OOT", fontsize=20)

        for i, var_name in enumerate(self.variables_to_plot):
            train_table = self.train_binning_tables[var_name]
            oot_table = self.oot_binning_tables.get(var_name)
            
            if oot_table is None:
                print(f"**警告**: 未找到变量 '{var_name}' 的OOT分箱表，跳过绘图。")
                axes[i, 0].set_visible(False)
                axes[i, 1].set_visible(False)
                continue

            # 为了对齐，确保oot_table包含所有train_table中的bins
            aligned_oot_table = train_table[['Bin']].merge(oot_table, on='Bin', how='left').fillna(0)

            self._plot_single_distribution(axes[i, 0], train_table, f"'{i}_{var_name}' - Train Set (训练集)")
            self._plot_single_distribution(axes[i, 1], aligned_oot_table, f"'{i}_{var_name}' - OOT Set (OOT集)")

        plt.tight_layout(rect=[0, 0.03, 1, 0.97])
        plt.show()






import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from matplotlib.ticker import PercentFormatter


class CategoryFeatureVisualizer:
    def __init__(self,
                 max_n_bins: int = 10,
                 min_category_ratio: float = 0.01,
                 random_state: int = 42):
        """
        参数说明：
        - max_n_bins: 聚合后类别最多保留几组（含Missing和Other）
        - min_category_ratio: 占比过低的类别会被归为 "Other"
        - random_state: KMeans 随机种子
        """
        self.max_n_bins = max_n_bins
        self.min_category_ratio = min_category_ratio
        self.random_state = random_state
        self.category_mappings = {}  # 存储每个变量的聚合映射
        self.order_dict = {}         # 存储每个变量的顺序（按坏账率排序）

    # ====== 统计每个类别的表现 ======
    def _summarize(self, X, y, var_name):
        df = pd.concat([X[var_name], y.rename("target")], axis=1)
        df[var_name] = df[var_name].astype('object')

        summary = (df.groupby(var_name, dropna=False)['target']
                     .agg(['count', 'mean'])
                     .rename(columns={'count': 'sample_count', 'mean': 'bad_rate'})
                     .reset_index())
        summary['sample_ratio'] = summary['sample_count'] / summary['sample_count'].sum()
        summary = summary.sort_values('sample_ratio', ascending=False).reset_index(drop=True)
        return summary

    # ====== 仅用 train 生成聚类规则 ======
    def _generate_mapping(self, summary, var_name):
        df = summary.copy()
        # 缺失值单独成类
        df_missing = df[df[var_name].isna()].copy()
        df_nonmiss = df[~df[var_name].isna()].copy()
        # 占比太小的类 → Other
        low_freq = df_nonmiss[df_nonmiss['sample_ratio'] < self.min_category_ratio].copy()
        main_part = df_nonmiss[df_nonmiss['sample_ratio'] >= self.min_category_ratio].copy()

        # 聚类数（保留 Missing + Other）
        n_clusters = max(1, self.max_n_bins - (1 if not df_missing.empty else 0) - (1 if not low_freq.empty else 0))

        # 若类别太多，则对坏账率进行KMeans聚类
        if len(main_part) > n_clusters:
            kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
            main_part['cluster'] = kmeans.fit_predict(main_part[['bad_rate']])
            main_part['cluster_label'] = main_part['cluster'].apply(lambda x: f'Cluster_{x+1}')
        else:
            main_part['cluster_label'] = main_part[var_name].astype(str)

        # 合并结果
        mapping = main_part[[var_name, 'cluster_label']]
        if not low_freq.empty:
            low_freq['cluster_label'] = 'Other'
            mapping = pd.concat([mapping, low_freq[[var_name, 'cluster_label']]])
        if not df_missing.empty:
            df_missing['cluster_label'] = 'Missing'
            mapping = pd.concat([mapping, df_missing[[var_name, 'cluster_label']]])

        # === 高效映射字典 ===
        mapping[var_name] = mapping[var_name].replace({None: np.nan}).fillna('_Missing_')
        mapping_dict = dict(zip(mapping[var_name], mapping['cluster_label']))

        # === 顺序：按训练集坏账率从小到大 ===
        tmp = df[[var_name, 'bad_rate']].copy()
        tmp[var_name] = tmp[var_name].replace({None: np.nan}).fillna('_Missing_')
        tmp['cluster_label'] = tmp[var_name].map(mapping_dict)
        order = (
            tmp.groupby('cluster_label', dropna=False)['bad_rate']
            .mean()
            .sort_values()
            .index.tolist()
        )

        # 保存映射与顺序
        self.category_mappings[var_name] = mapping_dict
        self.order_dict[var_name] = order

        return mapping_dict, order

    # ====== 绘制单变量对比 ======
    def _plot_single(self, ax_train, ax_oot, train_summary, oot_summary, var_name):
        order = self.order_dict[var_name]

        for ax, data, title in zip(
            [ax_train, ax_oot],
            [train_summary, oot_summary],
            ['Train Set', 'OOT Set']
        ):
            data_sorted = data.set_index('cluster_label').reindex(order).reset_index()
            sns.barplot(x='cluster_label', y='sample_ratio', data=data_sorted, ax=ax, color='skyblue', order=order)
            ax.set_ylabel('Sample Ratio', color='skyblue')
            ax.yaxis.set_major_formatter(PercentFormatter(1.0))
            ax.tick_params(axis='y', labelcolor='skyblue')

            ax2 = ax.twinx()
            sns.lineplot(x='cluster_label', y='bad_rate', data=data_sorted,
                         ax=ax2, color='red', marker='o', sort=False, errorbar=None)
            ax2.set_ylabel('Bad Rate', color='red')
            ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
            ax2.tick_params(axis='y', labelcolor='red')

            ax.set_title(f"{var_name} - {title}")
            ax.set_xlabel('')
            for tick in ax.get_xticklabels():
                tick.set_rotation(45)

    # ====== 主函数：仅用train生成聚类规则，然后复用到oot ======
    def fit_and_plot(self, X_train, y_train, X_oot, y_oot, categorical_vars):
        n_vars = len(categorical_vars)
        fig, axes = plt.subplots(n_vars, 2, figsize=(18, 6 * n_vars), squeeze=False)
        fig.suptitle("Categorical Feature Stability (Train vs OOT)", fontsize=20)

        for i, var in enumerate(categorical_vars):
            print(f"处理变量: {var}")

            # ① 仅用train生成聚类规则
            summary_train = self._summarize(X_train, y_train, var)
            mapping_dict, order = self._generate_mapping(summary_train, var)

            # ② 应用规则到Train与OOT
            def summarize_after_mapping(X, y, mapping):
                df = pd.concat([X[[var]], y.rename('target')], axis=1)
                df[var] = df[var].replace({None: np.nan}).fillna('_Missing_')
                df['cluster_label'] = df[var].map(mapping)
                summary = (df.groupby('cluster_label', dropna=False)['target']
                             .agg(['count', 'mean'])
                             .rename(columns={'count': 'sample_count', 'mean': 'bad_rate'})
                             .reset_index())
                summary['sample_ratio'] = summary['sample_count'] / summary['sample_count'].sum()
                return summary

            train_summary_final = summarize_after_mapping(X_train, y_train, mapping_dict)
            oot_summary_final = summarize_after_mapping(X_oot, y_oot, mapping_dict)

            # ③ 绘制分布对比
            self._plot_single(axes[i, 0], axes[i, 1],
                              train_summary_final, oot_summary_final, var)

        plt.tight_layout(rect=[0, 0.03, 1, 0.97])
        plt.show()

        return self



