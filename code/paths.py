"""Locations of the stored results and of the figure files."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def data(name):
    return os.path.join(ROOT, 'data', name)


def fig(name):
    folder = os.path.join(ROOT, 'paper', 'figs')
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, name)
