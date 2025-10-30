import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class NumericFeature_coder(BaseEstimator, TransformerMixin):
    def __init__(self, metric='woe'):
        self.metric = metric
        self.mapping_dict = {}
        self.new_fea = []
        self.df_train = None

    def num_fea_coder(self, X_train, y_train, X_oot, nums_list, num_split_points, X_val=None):
        """对数值型变量进行 WOE/TE 编码"""
        self.df_train = pd.concat([X_train, y_train], axis=1)
        target_name = y_train.name

        # 1️⃣ 基于训练集建立每个变量的映射
        for var in nums_list:
            split_points = num_split_points[var]
            self.get_map_coder(var, target_name, split_points, metric=self.metric)
            self.new_fea.append(f'{var}_{self.metric}')

        # 2️⃣ 编码函数（使用训练集映射）
        def dataset_coder(df_dataset):
            df = df_dataset.copy()
            for var in nums_list:
                split_points = num_split_points[var]
                df['bins'] = pd.cut(df[var], bins=split_points)
                df['bins'] = df['bins'].astype(str).fillna('Missing')
                mapping_var = self.mapping_dict[var]
                df[f'{var}_{self.metric}'] = df['bins'].map(mapping_var)
                df.drop(columns='bins', inplace=True)
            return df

        X_train_new = dataset_coder(X_train)
        X_oot_new = dataset_coder(X_oot)
        if X_val is not None:
            X_val_new = dataset_coder(X_val)
            return X_train_new, X_val_new, X_oot_new
        else:
            return X_train_new, X_oot_new

    def get_map_coder(self, var_name, target_name, split_points, metric='woe'):
        """基于训练集计算分箱映射表"""
        df = self.df_train.copy()
        df['bins'] = pd.cut(df[var_name], bins=split_points)
        df['bins'] = df['bins'].astype(str).fillna('Missing')

        agg_table = df.groupby('bins', dropna=False)[target_name].agg(['count', 'sum']).reset_index()
        eps = 1e-4
        total_goods = len(df) - df[target_name].sum()
        total_bads = df[target_name].sum()

        agg_table['woe'] = np.log(((agg_table['sum'] + eps) / total_bads) /
                                  ((agg_table['count'] - agg_table['sum'] + eps) / total_goods))
        agg_table['te'] = (agg_table['sum'] + eps) / (agg_table['count'] + eps)

        # 建立映射字典
        if metric == 'woe':
            self.mapping_dict[var_name] = dict(zip(agg_table['bins'], agg_table['woe']))
        elif metric == 'te':
            self.mapping_dict[var_name] = dict(zip(agg_table['bins'], agg_table['te']))
        else:
            raise ValueError("metric must be 'woe' or 'te'")
        return self





class CategoryFeatureCoder(BaseEstimator, TransformerMixin):
    def __init__(self, metric='woe', missing_sentinel='_Missing_'):
        """
        参数说明：
        - metric: 编码方式，可选 'woe' 或 'te'
        - missing_sentinel: 缺失值替代符号，需与 CategoryFeatureVisualizer 保持一致
        """
        self.metric = metric
        self.missing_sentinel = missing_sentinel
        self.mapping_dict = {}     # 输入：类别→cluster映射（来自 visualizer）
        self.woe_mapping = {}      # 输出：类别→WOE编码映射
        self.te_mapping = {}       # 输出：类别→TE编码映射
        self.new_fea = []          # 新特征名记录
        self.df_train = None

    # ===== 主接口 =====
    def cat_fea_coder(self, X_train, y_train, X_oot, mapping_dict, catg_fea_list, X_val=None):
        """对类别型变量进行 WOE/TE 编码"""
        self.df_train = pd.concat([X_train, y_train], axis=1)
        self.mapping_dict = mapping_dict
        target_name = y_train.name

        # === 1️⃣ 基于训练集计算编码映射 ===
        for var in catg_fea_list:
            self.get_map_coder(var, target_name)
            self.new_fea.append(f'{var}_{self.metric}')

        # === 2️⃣ 定义通用编码函数 ===
        def dataset_coder(df_dataset):
            df = df_dataset.copy()
            for var in catg_fea_list:
                if self.metric == 'woe':
                    mapper = self.woe_mapping[var]
                else:
                    mapper = self.te_mapping[var]
                df[var] = df[var].fillna(self.missing_sentinel)
                df[f'{var}_{self.metric}'] = df[var].map(mapper).fillna(mapper.get(self.missing_sentinel, 0))
            return df

        # === 3️⃣ 应用到各数据集 ===
        X_train_new = dataset_coder(X_train)
        X_oot_new = dataset_coder(X_oot)
        if X_val is not None:
            X_val_new = dataset_coder(X_val)
            return X_train_new, X_val_new, X_oot_new
        else:
            return X_train_new, X_oot_new

    # ===== 核心函数：生成编码映射 =====
    def get_map_coder(self, var_name, target_name):
        """基于训练集计算类别映射（支持WOE或TE）"""
        df = self.df_train.copy()

        # 填充缺失并映射到聚类标签
        df[var_name] = df[var_name].fillna(self.missing_sentinel)
        cluster_map = self.mapping_dict[var_name]
        df['_cluster'] = df[var_name].map(cluster_map).fillna('Missing')

        # 聚合统计
        agg = (
            df.groupby('_cluster', dropna=False)[target_name]
            .agg(['count', 'sum'])
            .reset_index()
            .rename(columns={'sum': 'bad'})
        )

        eps = 1e-6
        total_bads = agg['bad'].sum()
        total_goods = agg['count'].sum() - total_bads

        # 计算编码值
        agg['woe'] = np.log(
            ((agg['bad'] + eps) / total_bads) /
            ((agg['count'] - agg['bad'] + eps) / total_goods)
        )
        agg['te'] = (agg['bad'] + eps) / (agg['count'] + eps)

        cluster_woe_map = dict(zip(agg['_cluster'], agg['woe']))
        cluster_te_map = dict(zip(agg['_cluster'], agg['te']))

        # 缺失类兜底
        cluster_woe_map['Missing'] = cluster_woe_map.get('Missing', 0)
        cluster_te_map['Missing'] = cluster_te_map.get('Missing', 0)

        # === 构造 category→编码映射（直接展开） ===
        self.woe_mapping[var_name] = {
            cat: cluster_woe_map.get(cluster, cluster_woe_map['Missing'])
            for cat, cluster in cluster_map.items()
        }
        self.te_mapping[var_name] = {
            cat: cluster_te_map.get(cluster, cluster_te_map['Missing'])
            for cat, cluster in cluster_map.items()
        }

        # 明确保存缺失符号的编码
        self.woe_mapping[var_name][self.missing_sentinel] = cluster_woe_map['Missing']
        self.te_mapping[var_name][self.missing_sentinel] = cluster_te_map['Missing']

        return self


