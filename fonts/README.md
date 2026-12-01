# Fonts

The fonts the writer draws translations in, kept with Git LFS (`.gitattributes`): a clone
with `git lfs` installed has them, nothing to download. The prototype looks here when a font
is not next to the game font it was given (`palimpsest/languages.py`, `families`).

| Files | What for | Source | Licence |
|---|---|---|---|
| `PressStart2P-Regular.ttf` | the ladder, 8 px | fonts.google.com | OFL (`PressStart2P-OFL.txt`) |
| `ark-pixel-{10,12}px-proportional-latin.ttf` | the ladder, 10 and 12 px; Latin, Greek, Cyrillic | github.com/TakWolf/ark-pixel-font | OFL (`ArkPixel-OFL.txt`) |
| `Micro5-Regular.ttf` | the ladder's narrowest | fonts.google.com | OFL (`Micro5-OFL.txt`) |
| `Galmuri9.ttf`, `Galmuri11.ttf`, `DotGothic16-Regular.ttf` | the ladder's taller fonts, at 10, 12 and 16 px: capitals of 9, 11 and 13 px (`write.TALLER`) | github.com/quiple/galmuri, fonts.google.com | OFL (`Galmuri-OFL.txt`, `DotGothic16-OFL.txt`) |
| `Jersey10-Regular.ttf`, `PixelifySans.ttf` | layout benches | fonts.google.com | OFL (each `-OFL.txt`) |
| `fusion-pixel-{8,10,12}px-proportional-{latin,ja,zh_hans,zh_hant,ko}.ttf` | Chinese, Japanese, Korean | github.com/TakWolf/fusion-pixel-font | OFL (`FusionPixel-OFL.txt`, `FusionPixel-LICENSES/`) |
| `Galmuri{7,9,11}.ttf` | 8, 10, 12 px in place of a font lacking an alphabet's letters (Serbian, Macedonian); 9 and 11 also among the taller fonts above | github.com/quiple/galmuri | OFL (`Galmuri-OFL.txt`) |
| `NotoSans-Regular.ttf` | Latin, Greek and Cyrillic letters the pixel fonts lack (Kazakh, Ancient Greek) | github.com/notofonts | OFL (`Noto-OFL.txt`) |
| `NotoSans{Arabic,Armenian,Georgian,Hebrew,Thai,Lao}-Regular.ttf` | those scripts at the game font's size | github.com/notofonts | OFL (`Noto-OFL.txt`) |
| `NotoSans{Devanagari,Bengali,Oriya,Malayalam,Sinhala,Khmer,Myanmar}-Regular.ttf`, `NotoSans{Gurmukhi,Gujarati,Tamil,Telugu,Kannada}UI-Regular.ttf`, `NotoSerifTibetan-Regular.ttf` | scripts shaped by HarfBuzz | github.com/notofonts | OFL (`Noto-OFL.txt`) |
| `unifont-18.0.01.otf` | anything else in Unicode's first plane, 16 px | unifoundry.com | OFL or GPL 2+ with the font exception (`Unifont-OFL.txt`) |

One licence of a font Fusion Pixel is made from (`FusionPixel-LICENSES/miseki-bitmap`) is kept
out of the repository on purpose (`.gitignore`): the repository's checks refuse a word in it. It
ships with every Fusion Pixel release (TakWolf/fusion-pixel-font on GitHub, in the release
archives' `LICENSE` folder), and it is in the local fonts folder of the data.
