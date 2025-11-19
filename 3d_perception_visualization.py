import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib

folder_path = r'E:\桌面\XGBoost+SHAP\filtered_types'
all_data = []
file_names = []

for filename in os.listdir(folder_path):
    if filename.endswith('.csv'):
        file_path = os.path.join(folder_path, filename)
        print(f"读取文件: {filename}")
        df = pd.read_csv(file_path)

        df = df[(df['safer_label'] != -1) &
                (df['more_beautiful_label'] != -1) &
                (df['livelier_label'] != -1)]

        df['source_file'] = filename
        all_data.append(df)
        file_names.append(filename)

merged_df = pd.concat(all_data, ignore_index=True)

imbalance_types = {}

for _, row in merged_df.iterrows():
    safe_label = row['safer_label']
    beautiful_label = row['more_beautiful_label']
    lively_label = row['livelier_label']

    if safe_label == 1:
        s_code = 'S1'
    elif safe_label == 0:
        s_code = 'S0'
    else:
        s_code = 'Sx'

    if lively_label == 1:
        l_code = 'L1'
    elif lively_label == 0:
        l_code = 'L0'
    else:
        l_code = 'Lx'

    if beautiful_label == 1:
        b_code = 'B1'
    elif beautiful_label == 0:
        b_code = 'B0'
    else:
        b_code = 'Bx'

    imbalance_types[row.name] = f"{s_code}{l_code}{b_code}"

merged_df['imbalance_type'] = merged_df.index.map(imbalance_types)

matplotlib.rcParams['font.family'] = 'SimHei'
matplotlib.rcParams['axes.unicode_minus'] = False

fig = plt.figure(figsize=(12, 10), dpi=300)
ax = fig.add_subplot(111, projection='3d')

type_groups = merged_df.groupby('imbalance_type')

unique_types = list(type_groups.groups.keys())
colors = matplotlib.colormaps['tab20'].resampled(len(unique_types))

for i, (imbalance_type, group) in enumerate(type_groups):
    ax.scatter(group['predict_score_safer'],
               group['predict_score_more_beautiful'],
               group['predict_score_livelier'],
               c=[colors(i)],
               alpha=0.5,
               label=f'{imbalance_type} (n={len(group)})',
               zorder=1)

for i, (imbalance_type, group) in enumerate(type_groups):
    center_x = group['predict_score_safer'].mean()
    center_y = group['predict_score_more_beautiful'].mean()
    center_z = group['predict_score_livelier'].mean()

    count = len(group)

    label_text = f"{imbalance_type}\n(n={count})"

    ax.text(center_x, center_y, center_z,
            label_text,
            fontsize=20, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='black', alpha=0.8),
            zorder=10)

ax.set_xlim(0, 1.05)
ax.set_ylim(0, 1.05)
ax.set_zlim(0, 1.05)

ax.set_xlabel('Safety Score', fontsize=24, fontweight='bold')
ax.set_ylabel('Beauty Score', fontsize=24, fontweight='bold')
ax.set_zlabel('Liveliness Score', fontsize=24, fontweight='bold')
# plt.title('Global Perception Clustering', fontsize=16, fontweight='bold')

ax.legend(bbox_to_anchor=(0.95, 0.85), loc='center right', framealpha=0.7, fontsize=16)
plt.tight_layout()

save_path = os.path.join(r'E:\桌面\XGBoost+SHAP', 'perception_scores_3d.png')
plt.savefig(save_path, dpi=300)
print(f"图片已保存至: {save_path}")

print("\n失衡类型统计信息:")
for imbalance_type, group in type_groups:
    print(f"{imbalance_type}: {len(group)} 个样本")