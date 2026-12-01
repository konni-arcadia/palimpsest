# SPDX-License-Identifier: AGPL-3.0-only
"""How every text the player sees is laid out: Pillow's basic layout, asked by name.

Pillow chooses a font's layout when the font is loaded: raqm (HarfBuzz shaping, with kerning)
where its build has it, the basic layout otherwise. The Linux wheel has raqm, the macOS and
Windows wheels do not, so the same sentence came out 2.6 to 9 % narrower on Linux: a text could
fit, or wrap a word later, there and not in play. Every font the product draws with is loaded
here, with the layout named, so that the three machines draw a sentence to the same pixel.
(Scripts that need shaping, Arabic or Devanagari, are shaped by HarfBuzz itself in
scripts.Shaper, the same wheel everywhere, not by Pillow's layout.)

    font = textlayout.font(path, size)     # instead of ImageFont.truetype(path, size)
    font = textlayout.default()            # instead of Pillow's default font
"""

from PIL import ImageFont

LAYOUT = ImageFont.Layout.BASIC
NAME = "basic"


def font(path, size):
    """The font file at `path` at `size` pixels, laid out with the basic layout."""
    return ImageFont.truetype(path, size, layout_engine=LAYOUT)


def default():
    """Pillow's own default font (a short notice drawn without a font of the game's), laid out
    the same way."""
    f = ImageFont.load_default()
    return f.font_variant(layout_engine=LAYOUT) if isinstance(f, ImageFont.FreeTypeFont) else f
