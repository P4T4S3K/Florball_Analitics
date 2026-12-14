# Floorball AI Analytics – MVP 1 + 2

Lokální aplikace pro analýzu florbalových zápasů z videa:

- **MVP 1** – detekce hráčů (YOLO) a sledování (BoT-SORT s kompenzací pohybu kamery, vhodné i pro *sledující* kameru)
- **MVP 2** – rozpoznání týmů podle barvy dresu, čtení čísel dresů (OCR), identifikace hráčů ze soupisky,
  odhad **času na hřišti** a **počtu střídání**, ruční kontrola a opravy, export do Excelu/CSV

## Instalace

Python 3.10+ a [FFmpeg](https://ffmpeg.org/) (pro přehrávání anotovaného videa v prohlížeči).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[ocr]"
```

**NVIDIA GPU** (výrazně rychlejší): nejdřív nainstalujte PyTorch s CUDA podle
<https://pytorch.org/get-started/locally/>, pak teprve `pip install -e ".[ocr]"`.
Bez GPU vše běží na CPU (pomaleji; automaticky se zpracovává každý 3. snímek).
YOLO váhy a OCR modely se stáhnou automaticky při prvním spuštění.

## Spuštění

```bash
floorball-ai app
```

Otevře se prohlížeč se 4 stránkami:

1. **Nový zápas** – video (cesta na disku nebo nahrání), týmy, datum, soupisky (tabulka nebo CSV), třetiny.
2. **Analýza** – spuštění pipeline s průběhem, úprava soupisek/třetin/nastavení.
3. **Kontrola** – přiřazení barevných skupin k týmům (domácí, hosté, brankáři, rozhodčí), oprava hráčů
   u jednotlivých trackletů, mazání/přidávání střídání, historie oprav s možností vrácení.
4. **Výsledky** – odehraný čas, počet a průměrná délka střídání, časová osa střídání, anotované video, export.

Bez UI (dávkově):

```bash
floorball-ai analyze examples/match_example.yaml
floorball-ai render 1 --start 600 --duration 60
floorball-ai list
```

Data (databáze SQLite, mezivýsledky, výřezy hráčů) jsou v `./data`, jinou složku nastavíte proměnnou
`FLOORBALL_AI_DATA`.

## Soupiska (CSV)

```
jméno;číslo;formace;pozice
Jan Novák;1;;G
Petr Svoboda;10;1;F
```

`pozice` G = brankář. `formace` (1, 2, 3…) výrazně zpřesní odhad střídání – florbal střídá celé pětky,
takže pětka se počítá na hřišti, i když je kamera zrovna nevidí všechny.

## Jak to funguje

| Krok | Technologie | Výstup |
|---|---|---|
| Detekce hráčů | Ultralytics YOLO11 (třída *person*) | boxy v každém N-tém snímku |
| Tracking | BoT-SORT + GMC (sparse optical flow) | ID tracku napříč snímky |
| Týmy | barevný histogram dresu + KMeans, hlasování v tracku | skupina → role (domácí/hosté/brankář/rozhodčí) |
| Čísla dresů | EasyOCR (jen číslice) na nejostřejších výřezech, vážené hlasování, omezení na soupisku | číslo tracku |
| Identifikace | tým + číslo → hráč; tracklety stejného hráče se spojí; časové konflikty se zruší | tracklet → hráč |
| Střídání | pětky: podíl viděných členů v okně; jednotlivci: spojení výskytů s tolerancí mezery; oříznutí na třetiny | směny, odehraný čas |

Tracklety na střídačce (převážně „sedící“ boxy) se do času na hřišti nepočítají.

## Omezení a doporučení

- Odehraný čas je **odhad**. Sledující kamera nevidí celé hřiště; sloupec *jistota* ukazuje, jak velkou část
  střídání byl hráč skutečně vidět. Chyby opravte na stránce Kontrola.
- Čísla dresů se čtou spolehlivě jen tehdy, když jsou v obraze alespoň ~25–30 px vysoká. Doporučeno
  natáčet ve **Full HD a výš**, z vyvýšeného místa, bez silného zoomu ven.
- Diváci a lidé na střídačce bývají detekováni také – přiřaďte jejich skupinu/tracklety jako „ignorovat“.
- Obecný model *person* občas splete hráče v soubojích; pro přesnost dotrénujte vlastní florbalový model
  (`tools/extract_frames.py` připraví snímky k anotaci) a zadejte ho v nastavení jako *Model*.
- Homografie hřiště, heatmapy v souřadnicích hřiště, míček, střely, přihrávky a sestřihy jsou další fáze (MVP 3–6).

## Licence komponent

Ultralytics YOLO je pod **AGPL-3.0** – pro uzavřenou komerční distribuci je potřeba licence Ultralytics, nebo
detektor nahradit (např. RT-DETR/RF-DETR, Apache-2.0). EasyOCR: Apache-2.0. Streamlit: Apache-2.0.

## Testy

```bash
pip install -e ".[ocr,dev]"
pytest
```
