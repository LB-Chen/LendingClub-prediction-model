import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

class FeatureSelectorIVCorr(BaseEstimator, TransformerMixin):
    """
    自定义转换器：结合IV和相关性进行特征筛选。
    """
    def __init__(self, iv_threshold=0, corr_threshold=0.8, target_col='default',num_feature_list=None):
        self.iv_threshold = iv_threshold
        self.corr_threshold = corr_threshold
        self.target_col = target_col
        self.selected_features_ = []
        self.iv_scores_ = {}
        self.num_feature_list = num_feature_list
        self.binning_rules = None
        self.iv_table = {}

    def calc_and_select(self,X_train, y_train, max_n_bins=5, min_samples_size=0.05, binning_rules=None):
        self.binning_rules = binning_rules
        self.calc_iv(X_train, y_train, max_n_bins, min_samples_size)
        self.CorrIvSelector(X_train)
        return self.selected_features_

    def calc_iv(self, X_train, y_train, max_n_bins = 5, min_samples_size=0.05):
        min_samples_leaf = int(len(X_train) * min_samples_size)
        target_name = y_train.name
        if self.binning_rules is None:
            # 如果没有传入分箱，就利用cart进行分箱
            self.binning_rules = {}
            for var in self.num_feature_list:
                    tree = DecisionTreeClassifier(max_leaf_nodes=max_n_bins,
                                                  min_samples_leaf=min_samples_leaf,
                                                  criterion='gini')
                    df = pd.concat([X_train[[var]],y_train],axis=1)
                    df_no_missing = df[df[var].notna()]
                    tree.fit(df_no_missing[[var]], df_no_missing[target_name])
                    # --- 2. 提取分箱切点 ---
                    tree_structure = tree.tree_
                    split_thresholds = tree_structure.threshold[tree_structure.feature >= 0]
                    unique_splits = sorted(list(set(split_thresholds)))
                    self.binning_rules[var] = [-np.inf] + unique_splits + [np.inf]
                    df['Bin'] = pd.cut(df[var], bins=self.binning_rules[var])
                    table = df.groupby('Bin',dropna=False)[target_name].agg(['count','sum']).reset_index()
                    total_bads,total_goods = df[target_name].sum(), len(df)-df[target_name].sum()
                    table.rename(columns={'count':'total','sum':'bad'},inplace=True)
                    table['good'] = table['total'] - table['bad']
                    eps = 0.5
                    table['woe'] = np.log(((table['bad']+eps)/total_bads)/((table['good']+eps)/total_goods))
                    table['iv'] = (((table['bad']+eps)/total_bads) - ((table['good']+eps)/total_goods))* table['woe']
                    self.iv_scores_[var] = table['iv'].sum()
                    self.iv_table[var] = table[['Bin','good','bad','woe','iv']]
        elif self.binning_rules == {}:
            # 如果传入分箱的是空列表，则代表已经进行编码，就直接计算iv值
            for var in self.num_feature_list:
                df = pd.concat([X_train[[var]],y_train],axis=1)
                table = df.groupby(var, dropna=False)[target_name].agg(['count','sum']).reset_index()
                total_bads,total_goods = df[target_name].sum(), len(df)-df[target_name].sum()
                table.rename(columns={'count':'total','sum':'bad'},inplace=True)
                table['good'] = table['total'] - table['bad']
                eps = 0.5
                table['woe'] = np.log(((table['bad']+eps)/total_bads)/((table['good']+eps)/total_goods))
                table['iv'] = (((table['bad']+eps)/total_bads) - ((table['good']+eps)/total_goods))* table['woe']
                self.iv_scores_[var] = table['iv'].sum()
        return self

    def CorrIvSelector(self, X_train):
        num_list = [i for i,j in self.iv_scores_.items() if j>=self.iv_threshold]
        corr_matrix = X_train[num_list].corr().abs()
        features_to_drop = set()
        for i in range(len(corr_matrix.columns)):
            for j in range(i):
                feature_i, feature_j = corr_matrix.columns[i], corr_matrix.columns[j]
                if feature_i not in features_to_drop and feature_j not in features_to_drop:
                    if corr_matrix.iloc[i, j] > self.corr_threshold:
                        drop_feature = feature_j if self.iv_scores_[feature_i] > self.iv_scores_[feature_j] else feature_i
                        features_to_drop.add(drop_feature)
        
        self.selected_features_ = [f for f in num_list if f not in features_to_drop]
        print(f"IV/Corr筛选完成, 保留 {len(self.selected_features_)} 个特征。")
        return self