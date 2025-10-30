import pandas as pd
from sklearn.model_selection import train_test_split

def time_based_split(df: pd.DataFrame, 
                     date_column: str, 
                     target_column: str,
                     split_date: str = None, 
                     test_size:float = 0.0,
                     oot_size: float = None, 
                     random_state: int = 42):
    """
    对数据进行严格的时间序列划分，生成训练集、验证集和OOT集。

    划分逻辑:
    1. 使用 split_date 将数据分为“开发集”（之前）和“OOT集”（之后）。
    2. 将“开发集”随机划分为“训练集”和“验证集”。

    :param df: 包含所有数据的DataFrame
    :param date_column: 作为划分依据的日期列的名称 (e.g., 'issue_d')
    :param split_date: 用于划分OOT集的时间点 (e.g., '2017-12-31')
    :param target_column: 目标变量的列名 (e.g., 'target')
    :param test_size: 验证集在开发集中所占的比例
    :param random_state: 随机种子，确保每次划分结果一致
    :return: (X_train, X_val, X_oot, y_train, y_val, y_oot)
    """
    
    # --- 步骤 1: 确保日期列是datetime类型 ---
    # 这是进行时间比较的前提，非常重要！
    df[date_column] = pd.to_datetime(df[date_column])
    
    # --- 步骤 2: 根据时间点划分开发集和OOT集 ---
    if split_date:
        split_date_dt = pd.to_datetime(split_date)
        # 所有在 split_date 之前（包含当天）的数据作为开发集
        dev_df = df[df[date_column] <= split_date_dt].copy()
        # 所有在 split_date 之后的数据作为OOT集
        oot_df = df[df[date_column] > split_date_dt].copy()
        if dev_df.empty:
            raise ValueError("开发集为空，请检查 split_date 是否设置得过早。")
        if oot_df.empty:
            raise ValueError("OOT集为空，请检查 split_date 是否设置得过晚。")
        print(f"数据划分报告:")
        print(f"开发集 (<= {split_date}): {len(dev_df)} 条样本")
        print(f"OOT集 (> {split_date}): {len(oot_df)} 条样本")
    else:
        if not oot_size:
            print("请规定时间分割点或者oot集的比例")
        else:
            df = df.sort_values(by=date_column, ascending = True).reset_index(drop=True)
            split_index = int(len(df) * (1 - oot_size))
            dev_df = df.iloc[:split_index]
            oot_df = df.iloc[split_index:]
            print(f"开发集大小({dev_df[date_column].min()}-{dev_df[date_column].max()}): {len(dev_df)}条样本")
            print(f"OOT集大小({oot_df[date_column].min()}-{oot_df[date_column].max()}): {len(oot_df)}条样本")
            
    # --- 步骤 3: 准备特征(X)和目标(y) ---
    y_oot = oot_df[target_column]
    X_oot = oot_df.drop(columns=[target_column])
    
    y_dev = dev_df[target_column]
    X_dev = dev_df.drop(columns=[target_column])
    
    # --- 步骤 4: 将开发集随机划分为训练集和验证集 ---
    # 这里我们就可以放心地使用 train_test_split 了！
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, 
        y_dev, 
        test_size=test_size, 
        random_state=random_state,
        shuffle=True,       # 确保是随机划分
        stratify=y_dev      # 推荐使用分层抽样，确保训练集和验证集中好坏样本比例一致
    )
    
    print(f"训练集: {len(X_train)} 条样本")
    print(f"验证集: {len(X_val)} 条样本")
    
    return X_train, X_val, X_oot, y_train, y_val, y_oot