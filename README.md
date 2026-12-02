# Kafelki – wykrywanie pojazdów uprzywilejowanych

Program analizuje film i oznacza pojazdy z **włączonymi kogutami**, czyli
migającymi niebieskimi lub czerwonymi światłami ostrzegawczymi. Działa lokalnie,
na CPU, z modelami uruchamianymi przez OpenVINO.

- Pojazd z aktywnymi kogutami dostaje niebieską ramkę „AKTYWNE KOGUTY”, a lampa różową ramkę.
- Radiowóz, karetka czy wóz strażacki **bez** włączonych sygnałów to zwykły pojazd.
- Wyniki trafiają na stronę www (analiza na żywo) albo do plików MP4 i JSON.

| Sposób | Do czego |
|---|---|
| **Strona www** (`--app`) | Wgrywasz MP4, analiza leci na żywo w przeglądarce. Główny sposób użycia |
| **Analiza pliku** | Przetwarza cały MP4 (albo zdjęcie) i zapisuje wynik do plików |

---

## Wymagania

| Do czego | Co zainstalować |
|---|---|
| Wszystko lokalnie | Python 3.12 lub nowszy |
| Analiza pliku MP4 (zapis wyniku) | FFmpeg |
| Strona www bez Dockera | Node.js 20 lub nowszy (strona buduje się sama przy pierwszym `--app`) |
| Wszystko w Dockerze | Docker z Docker Compose (nic poza tym) |

Model detektora pojazdów (Mayaku Street) pobiera się z Hugging Face przy pierwszym
uruchomieniu. Później program działa bez internetu.

---

## Uruchomienie

### Docker (najprościej, Linux / Windows / macOS)

W katalogu głównym repozytorium:

```bash
docker compose up --build -d      # buduje i uruchamia backend + frontend
```

Otwórz **http://127.0.0.1:8080** i wybierz **Upload MP4**.

```bash
docker compose logs -f            # logi
docker compose down               # zatrzymanie
```

### Windows (PowerShell)

Jednorazowo, w katalogu głównym repozytorium:

```powershell
winget install -e --id Gyan.FFmpeg
winget install -e --id OpenJS.NodeJS.LTS
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Po instalacji FFmpeg i Node.js otwórz nowy terminal, żeby odświeżyć `PATH`.

Uruchamianie:

```powershell
.\wykryj.cmd --app                                 # strona www: http://127.0.0.1:8000, otwiera przeglądarkę
.\wykryj.cmd --app ".\filmy\KolumnaAlarmowa.mp4"   # strona, film startuje od razu
.\wykryj.cmd ".\filmy\KolumnaAlarmowa.mp4"         # analiza pliku do backend\wyniki\
```

Ctrl+C w terminalu zatrzymuje stronę.

### Linux / macOS / WSL (bash)

Jednorazowo, w katalogu głównym repozytorium:

```bash
sudo apt install ffmpeg nodejs npm python3-venv   # Ubuntu; na macOS: brew install ffmpeg node
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
```

Uruchamianie:

```bash
./wykryj.sh --app                               # strona www: http://127.0.0.1:8000 (Ctrl+C kończy)
./wykryj.sh --app filmy/KolumnaAlarmowa.mp4     # strona, film startuje od razu
./wykryj.sh filmy/KolumnaAlarmowa.mp4           # analiza pliku do backend/wyniki/
```

Skrypt szuka środowiska w `backend/.venv`, potem w `.venv`. Inne miejsce wskażesz
zmienną `VENV`, np. `VENV=~/kafelki-venv ./wykryj.sh --app`. W WSL środowisko
z Windowsa (`.venv\Scripts`) nie zadziała, potrzebne jest osobne, linuksowe.

Przy rozwijaniu frontendu użyj `uruchom.cmd` / `./uruchom.sh`: backend i Vite
(http://localhost:5173) przeładowują stronę po każdej zmianie kodu.

---

## Strona www

Uruchom `wykryj.cmd --app` / `./wykryj.sh --app` (albo Dockera) i:

1. **Upload MP4**: backend odtwarza film w jego tempie i analizuje każdą klatkę na bieżąco.
2. Obraz z ramkami pojawia się od razu. Ramkę mają tylko pojazdy z aktywnymi kogutami.
3. Kafelki odświeżają się kilka razy na sekundę:
   - **Pipeline FPS**: ile klatek na sekundę jest analizowanych,
   - **Active vehicles**: ile pojazdów ma teraz aktywne koguty,
   - **Flashing lights**: czy w kadrze migają koguty (pomarańczowe „Yes”),
   - **Alert latency**: czas od pierwszego widocznego błysku do `emergency_active: true`
     (mignięcia potrzebne do alarmu plus przetwarzanie klatki); przy kilku alarmach także średnia.
4. **Pause / Resume / Stop** sterują analizą, a **Export JSON** pobiera dane wszystkich klatek.

Gdy analiza nie nadąża za filmem, pomija starsze klatki zamiast się opóźniać.
Naraz działa jedna analiza: nowy film zastępuje poprzedni. Zamknięcie karty
zatrzymuje analizę. Stopka pokazuje, na jakim urządzeniu liczą modele.

### CPU, GPU, NPU

Sieci neuronowe (detektor pojazdów i model kogutów) liczą się przez OpenVINO na
urządzeniu wybranym opcją `--device` / `--beacon-device` albo zmiennymi
`KAFELKI_DEVICE` / `KAFELKI_BEACON_DEVICE`: `CPU` (domyślnie), `GPU` albo `NPU`.
Na komputerze z Intel Core Ultra warto sprawdzić `GPU` (zintegrowana karta Intela)
i `NPU`, np. `./wykryj.sh --app --device GPU --beacon-device NPU`. Reszta pracy
(dekodowanie filmu, analiza kolorów, rysowanie ramek) zawsze idzie na CPU.
Obraz Dockera nie ma sterowników GPU Intela, więc w Dockerze wszystko liczy na CPU.

## Analiza pliku

```bash
./wykryj.sh filmy/film.mp4                         # Windows: .\wykryj.cmd ".\filmy\film.mp4"
./wykryj.sh filmy/film.mp4 --model medium --conf 0.5
./wykryj.sh zdjecie.jpg
```

Film jest analizowany klatka po klatce, tak szybko, jak pozwala komputer.
Wyniki trafiają do `backend/wyniki/`:

| Wejście | Wynik |
|---|---|
| MP4 | `<nazwa>_vehicles.mp4` (film z ramkami, H.264, bez dźwięku) i `<nazwa>_vehicles.jsonl` |
| Zdjęcie (JPG, PNG, WebP, BMP, TIFF) | `<nazwa>_vehicles.png` i `<nazwa>_vehicles.json` |

Na zdjęciu program zaznacza tylko pojazdy. Z jednej klatki nie da się stwierdzić,
czy światło miga. Jeśli plik wynikowy już istnieje, program go nie nadpisze.
Wtedy podaj inny folder przez `--output-dir`.

### Opcje

| Opcja | Znaczenie | Domyślnie |
|---|---|---|
| `--app` | Strona www z analizą na żywo (też bez podania pliku) | – |
| `--port` / `--no-browser` | Port strony / nie otwieraj przeglądarki | `8000` / – |
| `--model nano\|medium` | Wielkość detektora pojazdów: szybszy albo dokładniejszy | `nano` |
| `--conf 0..1` | Próg pewności detektora pojazdów | `0.4` |
| `--device CPU\|GPU\|NPU` | Urządzenie detektora pojazdów | `CPU` |
| `--beacon-model plik.xml` | Inny model kogutów | `backend/models/weights_openvino_model/weights.xml` |
| `--no-beacon-model` | Bez modelu kogutów (tylko analiza kolorów) | – |
| `--beacon-device CPU\|GPU\|NPU` | Urządzenie modelu kogutów | `CPU` |
| `--beacon-conf 0..1` | Próg pewności modelu kogutów | `0.25` |
| `--beacon-interval s` | Co ile sekund uruchamiać model kogutów (do 1 s) | `0.4` |
| `--no-blue-contrast` | Starsza metoda wykrywania niebieskiego (do porównań) | – |
| `--output-dir folder` | Folder wyników | `backend/wyniki` |

CPU jest domyślne, bo na zintegrowanej karcie graficznej detektor działał wolniej
(ok. 50 ms zamiast ok. 22 ms na klatkę).

### Docker bez strony

Obraz narzędzia wiersza poleceń zawiera modele Nano i Medium:

```bash
docker build -t kafelki ./backend
mkdir -p wyniki
docker run --rm --network none \
  -v "$PWD/filmy/film.mp4:/input/film.mp4:ro" \
  -v "$PWD/wyniki:/data/wyniki" \
  kafelki /input/film.mp4
```

---

## Format wyników

Plik `*_vehicles.jsonl` ma jeden rekord JSON na klatkę. Zdjęcie daje jeden
taki rekord w `*_vehicles.json`:

```json
{"emergency_active": true, "vehicles": [{"confidence": 0.91, "box_2d": [412, 242, 651, 440]}]}
```

- `emergency_active`: czy w klatce jest choć jeden pojazd z aktywnymi kogutami,
- `box_2d`: ramka `[x_min, y_min, x_max, y_max]` w pikselach,
- `confidence`: pewność wykrycia pojazdu (0–1).

**Export JSON** ze strony zawiera więcej danych o każdej klatce:

```json
{
  "pipeline_fps": 29.8, "video_fps": 29.97,
  "frames": [{
    "frame_index": 120, "timestamp_s": 4.0, "skipped_frames": 0,
    "processing_latency_ms": 24.7, "emergency_active": true,
    "vehicles": [{"vehicle_class": "car", "confidence": 0.9, "box_2d": [412, 242, 651, 440],
                  "emergency_lights_active": true, "emergency_light_colors": ["blue"]}]
  }]
}
```

`skipped_frames` to liczba klatek pominiętych, bo analiza nie nadążała.
`processing_latency_ms` to czas od odczytu klatki do wyniku.

---

## Jak działa wykrywanie kogutów

1. **Detektor pojazdów** (Mayaku Street) znajduje pojazdy w każdej klatce.
2. **Śledzenie** łączy ramki tego samego pojazdu między klatkami. Przy cięciu
   montażowym zaczyna od nowa, żeby błyski z jednego ujęcia nie przeszły na inne auto.
3. Program patrzy na **pas dachu** każdego pojazdu i mierzy w nim jasność
   niebieskiego i czerwonego.
4. Kogut musi **migać**. Liczą się powtarzające się skoki jasności:
   - niebieski: 3 mignięcia w 2 s,
   - czerwony: 2 mignięcia w 2 s po obu stronach dachu.

   Stałe niebieskie niebo, znak czy niebieskie auto nie migają, więc nie dają alarmu.
5. **Model kogutów** (YOLO26) co 0,4 s szuka lamp na dachach. W miejscu znalezionej
   lampy program także sprawdza, czy miga.
6. Gdy detektor co najmniej 3 razy nazwie pojazd `emergency vehicle`, program przyjmuje
   u niego słabsze błyski (np. małe lampy karetki w dzień) i alarmuje już po 2 niebieskich
   mignięciach, czyli o jedno mignięcie szybciej. Sama klasa nie oznacza pojazdu jako
   uprzywilejowanego.

**Ograniczenia:** dalekie, małe lub zasłonięte koguty w dzień mogą zostać pominięte.
Migające odbicia mogą czasem dać fałszywy alarm. Wynik zależy też od tego, czy
detektor w ogóle znajdzie pojazd.

## Modele

| Model | Rola | Plik |
|---|---|---|
| [Mayaku Street Nano](https://huggingface.co/enazif/mayaku-n-det-street) / [Medium](https://huggingface.co/enazif/mayaku-m-det-street), INT8 | Detektor pojazdów | pobierany z Hugging Face |
| YOLO26s (nasz), 5 klas lamp | Model kogutów | `backend/models/weights_openvino_model/weights.xml` + `.bin` |

Wagi modelu kogutów są w `backend/models/weights.pt`. Eksport do OpenVINO
(wymaga pakietu `ultralytics`):

```bash
yolo export model=backend/models/weights.pt format=openvino imgsz=640 half=True
```

---

## Testy

```bash
cd backend
../.venv/bin/python -m unittest test_emergency_lights          # Windows: ..\.venv\Scripts\python.exe -m unittest test_emergency_lights
```

## Struktura repozytorium

```
backend/
  detect_vehicles.py       detekcja, śledzenie, wykrywanie kogutów, tryby i opcje
  beacon_detector.py       model kogutów (YOLO26) przez OpenVINO
  paced_video.py           odtwarzanie filmu w jego tempie (analiza na żywo)
  web_api.py               serwer dla strony www (Flask)
  test_emergency_lights.py testy
  models/                  model kogutów
  Dockerfile, requirements.txt, wykryj.cmd
frontend/                  strona www (React + Vite, w Dockerze Nginx)
compose.yaml               Docker: backend + frontend
wykryj.cmd / wykryj.sh     strona www (--app) i analiza plików (Windows / bash)
uruchom.cmd / uruchom.sh   rozwijanie frontendu: backend + Vite z przeładowaniem
filmy/, wyniki/            filmy testowe i wyniki (poza Git)
```
