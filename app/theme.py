"""Paleta y helpers de estilo compartidos por toda la app (misma paleta
validada usada en el notebook, para que dashboard y analisis se vean como
un unico sistema)."""

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
MAGENTA = "#e87ba4"
VIOLET = "#4a3aa7"

GOOD = "#0ca30c"
CRITICAL = "#d03b3b"

CATEGORICAL = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET]

SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#184f95"]

PLOTLY_LAYOUT = dict(
    paper_bgcolor=SURFACE,
    plot_bgcolor=SURFACE,
    font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=INK_PRIMARY),
    xaxis=dict(gridcolor=GRIDLINE, zerolinecolor=AXIS, linecolor=AXIS),
    yaxis=dict(gridcolor=GRIDLINE, zerolinecolor=AXIS, linecolor=AXIS),
    margin=dict(l=10, r=10, t=50, b=10),
)


def style_fig(fig, **layout_overrides):
    fig.update_layout(**PLOTLY_LAYOUT)
    if layout_overrides:
        fig.update_layout(**layout_overrides)
    return fig
