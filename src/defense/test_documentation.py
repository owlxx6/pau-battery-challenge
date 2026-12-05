"""Tests of the helpers of documentation.pdf (no data, no model): horizon classes, number format, page layout."""
import numpy as np
import pandas as pd

from src.defense import documentation, documentation_analysis


def test_horizon_table_puts_each_forecast_in_its_class():
    records = pd.DataFrame({"horizon": [10.0, 50.0, 51.0, 700.0, 701.0, 2000.0], "soh_true": [90.0] * 6,
                            "soh_pred": [90.0, 93.0, 88.0, 96.0, 90.0, 99.0]})
    table = documentation_analysis.horizon_table(records).set_index("horizon_class")
    assert list(table.index) == documentation_analysis.LABELS
    assert table.loc["0-50", "forecasts"] == 2 and table.loc["50-150", "forecasts"] == 1  # 50 belongs to 0-50 (right-closed classes)
    assert table.loc["300-700", "over5"] == 1 and table.loc[">1500", "over5"] == 1 and table["forecasts"].sum() == 6


def test_french_number_format():
    assert documentation.fr(4.2406) == "4,24" and documentation.fr(5.0, 0) == "5" and documentation.fr(float("nan")) == "n/d"


def test_page_text_stays_inside_the_page_and_the_cursor_moves_down():
    page = documentation.Page(1, 1, "Titre")
    before = page.y
    page.paragraph("Un paragraphe assez long pour passer sur plusieurs lignes. " * 8)
    assert page.y > before and page.overflow() < 0
    box_right = max(text.get_window_extent(page.renderer).x1 for text in page.fig.texts) / page.fig.dpi
    assert box_right <= documentation.PAGE_W - documentation.MARGIN + 0.05
    assert np.isfinite(page.y)
