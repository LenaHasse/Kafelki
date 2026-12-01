# Kafelki

Pipeline przyjmuje zdjęcie albo plik MP4. Zapisuje materiał z ramkami oraz dane
detekcji. Wszystkie wykryte pojazdy otrzymują etykietę `vehicle`.

## Docker

Zbuduj obraz i utwórz katalog na wyniki.

```bash
docker build -t kafelki .
mkdir -p wyniki
```

Wskaż plik wejściowy z bieżącego katalogu. Kontener zapisze wyniki w lokalnym
katalogu `wyniki/`. Obraz zawiera modele Nano i Medium, więc detekcja może
działać bez dostępu do sieci.

```bash
docker run --rm --network none \
  -v "$PWD/zdjecie.jpg:/input/zdjecie.jpg:ro" \
  -v "$PWD/wyniki:/data/wyniki" \
  kafelki /input/zdjecie.jpg

docker run --rm --network none \
  -v "$PWD/nagranie.mp4:/input/nagranie.mp4:ro" \
  -v "$PWD/wyniki:/data/wyniki" \
  kafelki /input/nagranie.mp4 --model medium --conf 0.5
```

## Uruchomienie lokalne

Do zapisu MP4 potrzebny jest FFmpeg z enkoderem `libx264`, dostępny w `PATH`
(na macOS można go zainstalować przez `brew install ffmpeg`).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python detect_vehicles.py zdjecie.jpg
python detect_vehicles.py nagranie.mp4
python detect_vehicles.py nagranie.mp4 --model medium --conf 0.5 --output-dir wyniki-medium
```

Domyślnie działa Mayaku Street Nano INT8 w OpenVINO na CPU z progiem pewności
`0.4`. Przy pierwszym uruchomieniu wybrany model zostanie pobrany z Hugging Face.
Można użyć większego wariantu przez `--model medium`. [Mayaku Street Nano](https://huggingface.co/enazif/mayaku-n-det-street) · [Mayaku Street Medium](https://huggingface.co/enazif/mayaku-m-det-street)

## Wyniki

- Zdjęcie daje pliki `*_vehicles.png` oraz `*_vehicles.json`.
- Film daje pliki `*_vehicles.mp4` oraz `*_vehicles.jsonl`. JSONL zawiera jeden
  rekord na klatkę, z indeksem od zera i czasem obliczonym z nominalnego FPS.
  Wynikowy MP4 jest zapisany w H.264, ma stałą liczbę klatek na sekundę i jest bez dźwięku.

W obu formatach pole `vehicles` zawiera listę detekcji. Pusta lista oznacza brak
pojazdów wykrytych przy wybranym progu. Współrzędne `box_2d` mają kolejność
`[x_min, y_min, x_max, y_max]` i są podane w pikselach wejścia. Prawa i dolna
krawędź są wyłączne. Przykładowy wynik dla zdjęcia:

```json
{"vehicles": [{"label": "vehicle", "confidence": 0.87, "box_2d": [112, 80, 359, 241]}]}
```
