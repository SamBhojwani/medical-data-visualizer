
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


def draw_cat_plot():
    # Import data
    df = pd.read_csv('medical_examination.csv')

    # Add overweight column
    df['overweight'] = (
        df['weight'] / ((df['height'] / 100) ** 2) > 25
    ).astype(int)

    # Normalize cholesterol and gluc
    df['cholesterol'] = (df['cholesterol'] > 1).astype(int)
    df['gluc'] = (df['gluc'] > 1).astype(int)

    # Create categorical plot data
    df_cat = pd.melt(
        df,
        id_vars=['cardio'],
        value_vars=[
            'active',
            'alco',
            'cholesterol',
            'gluc',
            'overweight',
            'smoke'
        ]
    )

    # Group and count data
    df_cat = (
        df_cat.groupby(['cardio', 'variable', 'value'])
        .size()
        .reset_index(name='total')
    )

    # Draw categorical plot
    fig = sns.catplot(
        data=df_cat,
        x='variable',
        y='total',
        hue='value',
        col='cardio',
        kind='bar'
    )

    fig.set_axis_labels('variable', 'total')
    fig.set_titles('Cardio = {col_name}')

    # Save and return Matplotlib figure
    fig.figure.savefig('catplot.png')

    return fig.figure


def draw_heat_map():
    # Import data
    df = pd.read_csv('medical_examination.csv')

    # Add overweight column
    df['overweight'] = (
        df['weight'] / ((df['height'] / 100) ** 2) > 25
    ).astype(int)

    # Normalize cholesterol and gluc
    df['cholesterol'] = (df['cholesterol'] > 1).astype(int)
    df['gluc'] = (df['gluc'] > 1).astype(int)

    # Clean data using all five conditions together
    df = df[
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # Calculate correlation matrix
    corr = df.corr()

    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # Set up matplotlib figure
    fig, ax = plt.subplots(figsize=(12, 12))

    # Draw heatmap
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt='.1f',
        square=True,
        linewidths=0.5,
        center=0,
        cbar_kws={'shrink': 0.5}
    )

    # Save and return figure
    fig.savefig('heatmap.png')

    return fig
