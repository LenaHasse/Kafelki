# Kafelki

Pipeline przyjmuje zdjęcie albo plik MP4. Zapisuje materiał z ramkami oraz dane
detekcji. W filmie śledzi pojazdy i zaznacza te, na których wykrył migające
niebieskie lub czerwone światła ostrzegawcze.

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

### Windows (PowerShell)

Otwórz terminal w katalogu zawierającym `detect_vehicles.py`. Do przetwarzania
MP4 potrzebny jest FFmpeg. Jeśli masz go już w `.venv\Scripts`, skrypt znajdzie
go automatycznie. W przeciwnym razie zainstaluj FFmpeg i otwórz nowy terminal,
żeby odświeżyć `PATH`.

```powershell
winget install -e --id Gyan.FFmpeg
```

Jeśli nie masz jeszcze `.venv`, utwórz je i zainstaluj zależności.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Film uruchomisz jedną komendą. Wyniki trafią do katalogu `wyniki` w projekcie.

```powershell
.\wykryj.cmd "C:\Filmy\moje nagranie.mp4"
```

Domyślnie program wykrywa niebieskie błyski na podstawie zmian kontrastu nad
dachem pojazdu. Do porównań z wcześniejszym trybem użyj `--no-blue-contrast`.

Jeśli masz Pythona 3.14, możesz użyć `py -3.14` w poleceniu tworzącym środowisko.
Jeśli `python` otwiera Microsoft Store, użyj launchera `py` albo podaj pełną
ścieżkę do zainstalowanego `python.exe`.

### Linux i macOS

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

W obu formatach pole `vehicles` zawiera listę detekcji. Każda ma etykietę
`vehicle` i oryginalną klasę Mayaku w polu `vehicle_class`. Pusta lista oznacza
brak pojazdów wykrytych przy wybranym progu. Współrzędne `box_2d` mają kolejność
`[x_min, y_min, x_max, y_max]` i są podane w pikselach wejścia. Prawa i dolna
krawędź są wyłączne. Przykładowy wynik dla zdjęcia:

```json
{"vehicles": [{"label": "vehicle", "vehicle_class": "car", "confidence": 0.87, "box_2d": [112, 80, 359, 241]}]}
```

W MP4 każda detekcja dostaje `track_id`, `emergency_lights_active`
oraz listę potwierdzonych kolorów `emergency_light_colors`.
Skrypt szuka co najmniej trzech niebieskich błysków w tym samym obszarze
pojazdu w dwusekundowym oknie. Dla czerwieni wymaga co najmniej trzech
błysków w tym oknie po każdej stronie strefy dachu auta lub ciężarówki.
Pomija fragmenty nakładające się na ramkę sąsiedniego pojazdu podczas
analizy czerwieni. Potwierdzone miganie ustawia `emergency_lights_active`
na `true` i daje niebieską ramkę z etykietą „AKTYWNE KOGUTY”.
`false` oznacza brak potwierdzonego migania.

Analiza działa lokalnie i opiera się na kolorze oraz rytmie błysków.
Dalekie lub zasłonięte światła, pojedynczy czerwony kogut i pojazdy pominięte
przez model mogą zostać pominięte. Migające odbicia mogą dać fałszywy wynik.
