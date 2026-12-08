
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import sys
import matplotlib.patches as mpatches
import matplotlib as mpl

mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42

mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial']

PALETTE = {
    "GH": '#63859c',     
    "SI": '#aa5441',}

HUE_ORDER = ["GH", "SI"]

df1 = pd.read_csv('/Volumes/lab-windingm/home/users/cochral/LRS/AttractionRig/analysis/social-isolation/n10/group-housed/nearest_neighbour.csv')
df1['condition'] = 'GH'

df2 = pd.read_csv('/Volumes/lab-windingm/home/users/cochral/LRS/AttractionRig/analysis/social-isolation/n10/socially-isolated/nearest_neighbour.csv')
df2['condition'] = 'SI'


df = pd.concat([df1, df2], ignore_index=True)
df['approach_angle'] = pd.to_numeric(df['approach_angle'], errors='coerce')

bins = list(range(0, 90, 1))  # [0, 10, 20, ..., 100]
df['bin'] = pd.cut(df['head_distance'], bins, include_lowest=True) #body-body ; closest_node_distance ; head_distance
df['bin_right'] = df['bin'].apply(lambda x: x.right).astype(float)


df_plot = (
    df.groupby(['condition', 'filename', 'bin_right'], as_index=False)['approach_angle']
      .mean()
)

plt.figure(figsize=(2, 2))

ax = sns.lineplot(
    data=df_plot,
    x='bin_right',
    y='approach_angle',
    hue='condition',
    errorbar=('ci', 95), palette=PALETTE, hue_order=HUE_ORDER)

plt.ylim(0, 180)  # approach_angle is in degrees (0–180); 0.6–1.1 was the normalised-speed range
plt.xlim(0,10)
plt.xlabel('Nearest Neighbour Distance From Head (mm)', fontsize=14)
plt.ylabel('Approach angle (°)', fontsize=14)
plt.subplots_adjust(wspace=0.3, hspace=0.4)
# plt.suptitle('Speed vs Nearest Neighour Distance From Head', fontsize=16, fontweight='bold')

ax.legend(
    title=None,
    frameon=False,
    fontsize=11,
    loc='upper right'
)

sns.despine()
plt.savefig('/Users/cochral/repos/behavioural-analysis/plots/lrs_paper/FIGURE-2/group-v-iso/nearest-neighbour-distance-approach_angle.pdf', format='pdf', bbox_inches='tight')

plt.close()