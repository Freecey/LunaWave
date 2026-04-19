"""
Styled visualizer with Luna's aesthetic 💜
"""

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np


class LunaStyle:
    """
    Luna's signature style for visualizations.
    """
    
    # Color palette
    DEEP_SPACE = '#0d1117'
    DARK_PURPLE = '#161b22'
    LUNA_PURPLE = '#7B2CBF'
    BRIGHT_PURPLE = '#9D4EDD'
    LAVENDER = '#C77DFF'
    SOFT_WHITE = '#e6edf3'
    BORDER_GRAY = '#30363d'
    
    # Colormaps
    LUNA_CMAPS = {
        'luna': ['#0d1117', '#7B2CBF', '#9D4EDD', '#C77DFF', '#e6edf3'],
        'luna_magma': 'magma',
        'luna_viridis': 'viridis',
        'luna_plasma': 'plasma',
    }
    
    @classmethod
    def set_global_style(cls):
        """Apply Luna's style globally to matplotlib."""
        plt.style.use('dark_background')
        
        # Set default colors
        plt.rcParams['figure.facecolor'] = cls.DEEP_SPACE
        plt.rcParams['axes.facecolor'] = cls.DEEP_SPACE
        plt.rcParams['axes.edgecolor'] = cls.BORDER_GRAY
        plt.rcParams['axes.labelcolor'] = cls.SOFT_WHITE
        plt.rcParams['axes.titlecolor'] = cls.SOFT_WHITE
        plt.rcParams['xtick.color'] = cls.SOFT_WHITE
        plt.rcParams['ytick.color'] = cls.SOFT_WHITE
        plt.rcParams['text.color'] = cls.SOFT_WHITE
        plt.rcParams['figure.edgecolor'] = cls.DEEP_SPACE
        plt.rcParams['legend.facecolor'] = cls.DARK_PURPLE
        plt.rcParams['legend.edgecolor'] = cls.BORDER_GRAY
        plt.rcParams['legend.labelcolor'] = cls.SOFT_WHITE
    
    @classmethod
    def create_gradient_cmap(cls, name='luna'):
        """Create a custom gradient colormap."""
        colors = cls.LUNA_CMAPS.get(name, cls.LUNA_CMAPS['luna'])
        if isinstance(colors, str):
            return colors
        
        return mcolors.LinearSegmentedColormap.from_list(name, colors)
    
    @classmethod
    def create_figure(cls, figsize=(12, 6)):
        """Create a figure with Luna's styling."""
        fig, ax = plt.subplots(figsize=figsize)
        fig.patch.set_facecolor(cls.DEEP_SPACE)
        ax.set_facecolor(cls.DARK_PURPLE)
        return fig, ax
    
    @classmethod
    def style_axis(cls, ax, title=None, xlabel=None, ylabel=None):
        """Apply Luna's styling to an axis."""
        ax.set_facecolor(cls.DARK_PURPLE)
        
        if title:
            ax.set_title(title, color=cls.SOFT_WHITE, fontsize=14, fontweight='bold')
        if xlabel:
            ax.set_xlabel(xlabel, color=cls.SOFT_WHITE)
        if ylabel:
            ax.set_ylabel(ylabel, color=cls.SOFT_WHITE)
        
        ax.tick_params(colors=cls.SOFT_WHITE)
        
        for spine in ax.spines.values():
            spine.set_color(cls.BORDER_GRAY)
    
    @classmethod
    def add_colorbar(cls, fig, ax, mappable):
        """Add a styled colorbar."""
        cbar = fig.colorbar(mappable, ax=ax)
        cbar.ax.set_facecolor(cls.DARK_PURPLE)
        cbar.ax.yaxis.set_tick_params(color=cls.SOFT_WHITE)
        cbar.outline.set_color(cls.BORDER_GRAY)
        return cbar


def apply_luna_style(func):
    """Decorator to apply Luna's style to visualization functions."""
    def wrapper(*args, **kwargs):
        LunaStyle.set_global_style()
        return func(*args, **kwargs)
    return wrapper


if __name__ == "__main__":
    # Demo
    LunaStyle.set_global_style()
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.linspace(0, 10, 100)
    y = np.sin(x)
    
    ax.plot(x, y, color=LunaStyle.LAVENDER, linewidth=2)
    LunaStyle.style_axis(ax, title="✨ Luna's Wave", xlabel="Time", ylabel="Amplitude")
    
    plt.tight_layout()
    plt.show()
