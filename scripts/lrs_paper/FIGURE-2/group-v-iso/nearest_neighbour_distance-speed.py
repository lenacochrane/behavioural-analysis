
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

bins = np.arange(0, 90.5, 0.5)
df['bin'] = pd.cut(df['head_distance'], bins, include_lowest=True) #body-body ; closest_node_distance ; head_distance
df['bin_right'] = df['bin'].apply(lambda x: x.right).astype(float)


df = df[df['bin_right'] >= 1]  


# ===================== RAW SPEED (not normalised) =====================

df_plot_raw = (
    df.groupby(['condition', 'filename', 'bin_right'], as_index=False)['speed_tail']
      .mean()
)

df_plot_raw = df_plot_raw[df_plot_raw['bin_right'] <= 10]

plt.figure(figsize=(2, 2))

ax = sns.lineplot(
    data=df_plot_raw,
    x='bin_right',
    y='speed_tail',
    hue='condition',
    errorbar=('ci', 95), palette=PALETTE, hue_order=HUE_ORDER)

plt.xlim(0,10)
plt.ylim(0.5, 1.1)
plt.xlabel('Nearest Neighbour Distance From Head (mm)', fontsize=14)
plt.ylabel('Speed (mm/s)', fontsize=14)
plt.subplots_adjust(wspace=0.3, hspace=0.4)

ax.legend(
    title=None,
    frameon=False,
    fontsize=11,
    loc='upper right'
)

sns.despine()
plt.savefig('/Users/cochral/repos/behavioural-analysis/plots/lrs_paper/FIGURE-2/group-v-iso/nearest-neighbour-distance-speed-raw.pdf', format='pdf', bbox_inches='tight')

plt.close()


# ===================== NORMALISED SPEED =====================

baseline = (
    df[(df['bin_right'] >= 10) & (df['bin_right'] < 20)]
      .groupby(['condition', 'filename'], as_index=False)['speed_tail']
      .mean()
      .rename(columns={'speed_tail': 'mean_speed_10_20'})
)

df = df.merge(baseline, on=['condition', 'filename'], how='left')
df = df.dropna(subset=['mean_speed_10_20']).copy()
df['speed_norm'] = df['speed_tail'] / df['mean_speed_10_20']


df_plot = (
    df.groupby(['condition', 'filename', 'bin_right'], as_index=False)['speed_norm']
      .mean()
)

df_plot = df_plot[df_plot['bin_right'] <= 10]

plt.figure(figsize=(2, 2))

ax = sns.lineplot(
    data=df_plot,
    x='bin_right',
    y='speed_norm',
    hue='condition',
    errorbar=('ci', 95), palette=PALETTE, hue_order=HUE_ORDER)

plt.ylim(0.6,1.1)
plt.xlim(0,10)
plt.xlabel('Nearest Neighbour Distance From Head (mm)', fontsize=14)
plt.ylabel('Speed (mm/s)', fontsize=14)
plt.subplots_adjust(wspace=0.3, hspace=0.4)
# plt.suptitle('Speed vs Nearest Neighour Distance From Head', fontsize=16, fontweight='bold')

ax.legend(
    title=None,
    frameon=False,
    fontsize=11,
    loc='upper right'
)

sns.despine()
plt.savefig('/Users/cochral/repos/behavioural-analysis/plots/lrs_paper/FIGURE-2/group-v-iso/nearest-neighbour-distance-speed.pdf', format='pdf', bbox_inches='tight')

plt.close()