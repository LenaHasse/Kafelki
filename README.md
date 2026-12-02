# Kafelki

Pipeline przyjmuje zdjęcie albo plik MP4. Zapisuje materiał z ramkami oraz dane
detekcji. W filmie śledzi pojazdy i zaznacza te, na których wykrył migające
niebieskie lub czerwone światła ostrzegawcze.

## Docker

Zbuduj obraz i utwórz katalog na wyniki.

```bash
docker build -t kafelki ./backend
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

## Docker na Intel Core Ultra (iGPU, NPU, DL Streamer)

Obraz backendu bazuje na `intel/dlstreamer:2026.2.0-ubuntu24`. Zawiera on
OpenVINO z obsługą CPU, GPU i NPU, sterowniki iGPU i NPU, sprzętowe dekodowanie
wideo (VA) oraz elementy DL Streamera. Na Linuxie Docker nie spowalnia obliczeń.
iGPU i NPU trafiają do kontenera bezpośrednio.

Na komputerze z Ubuntu potrzebne są Docker (`sudo apt install docker.io
docker-compose-v2 docker-buildx`) i sterowniki jądra: `/dev/dri/renderD128` dla
iGPU oraz `/dev/accel/accel0` dla NPU. Skrypt `run-intel.sh` sam wykrywa
urządzenia i przekazuje je do kontenera z właściwymi grupami.

```bash
./run-intel.sh diagnose filmy/KolumnaAlarmowa.mp4   # czy kontener widzi iGPU/NPU + pomiar modeli
./run-intel.sh                                      # backend + frontend: http://127.0.0.1:8080
./run-intel.sh dlstreamer filmy/KolumnaAlarmowa.mp4 # analiza potokiem DL Streamer -> wyniki/
./run-intel.sh test                                 # testy w kontenerze
./run-intel.sh down                                 # zatrzymanie
```

`diagnose` na końcu wypisuje zalecane urządzenia, np. `KAFELKI_DEVICE=GPU`.
Zapisz je w pliku `.env` w katalogu głównym. `docker compose` wczyta je przy
następnym uruchomieniu. Bez `.env` wszystkie modele liczą na CPU.

### Test na Windowsie przez WSL

Docker działa w Ubuntu w WSL, bez Docker Desktop. W WSL nie ma iGPU ani NPU
Intela, więc wszystko liczy się na CPU. To wystarcza, żeby sprawdzić budowanie,
stronę i potok DL Streamer.

1. W Ubuntu w WSL zainstaluj Dockera, jeśli jeszcze go nie ma:
   `sudo apt install docker.io docker-compose-v2 docker-buildx` i
   `sudo usermod -aG docker $USER`. Potem w PowerShell wykonaj `wsl --shutdown`
   i otwórz Ubuntu ponownie.
2. Otwórz terminal Ubuntu (`wsl` w PowerShell) i przejdź do repozytorium:
   `cd /mnt/c/Users/<użytkownik>/repozytoria/kafelki/Kafelki`.
3. Uruchom te same polecenia co wyżej, np. `./run-intel.sh`, i otwórz
   [http://127.0.0.1:8080](http://127.0.0.1:8080) w przeglądarce w Windowsie.

Terminal Ubuntu musi zostać otwarty. Gdy zamkniesz ostatni terminal WSL,
Windows wyłącza Ubuntu razem z Dockerem i kontenerami.

### Potok DL Streamer

`dlstreamer_pipeline.py` buduje potok GStreamera. `decodebin3` dekoduje film
na iGPU, jeśli jest dostępne. `gvadetect` uruchamia model kogutów (YOLO26)
na urządzeniu z `--beacon-device`, domyślnie co 12 klatek. Następnie `gvapython`
uruchamia `kafelki_gva.py`. Ten moduł wykrywa pojazdy detektorem Mayaku
(`--device`), liczy błyski logiką z `detect_vehicles.py`, rysuje ramki i zapisuje
JSONL. Na końcu `gvafpscounter` mierzy FPS, a enkoder H.264 zapisuje MP4.
Na iGPU jest to `vah264enc`, bez niego `openh264enc`.

Detektor pojazdów działa w Pythonie, a nie w `gvadetect`, bo Mayaku ma własne
dekodowanie wyników sieci. Żeby przenieść go do `gvadetect`, trzeba napisać
konwerter albo zamienić model na YOLO wytrenowane na pojazdach.

## Uruchomienie lokalne

### Windows (PowerShell)

Otwórz terminal w katalogu `backend/`. Do przetwarzania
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

Film uruchomisz jedną komendą. Wyniki trafią do katalogu `backend/wyniki/`.

```powershell
.\wykryj.cmd "C:\Filmy\moje nagranie.mp4"
```

Domyślnie program wykrywa niebieskie błyski na podstawie zmian kontrastu nad
dachem pojazdu. Do porównań z wcześniejszym trybem użyj `--no-blue-contrast`.

#### Okno z analizą podczas odtwarzania

Uruchom aplikację bez argumentów i wybierz film albo podaj MP4 od razu.
`wykryj.cmd` działa z katalogu `backend/` i z katalogu głównego repozytorium.
Skrypt używa `.venv` z `backend/`, a jeśli go tam nie ma, z katalogu głównego.

```powershell
.\wykryj.cmd
.\wykryj.cmd --app ".\filmy\KolumnaAlarmowa.mp4"
```

Okno odtwarza film z jego nominalną liczbą klatek na sekundę i nanosi wyniki
analizy na bieżąco. Różowa ramka obrysowuje lampę znalezioną przez model albo
widoczny błysk przypisany do aktywnych kogutów. Okno domyślnie ładuje
`models/weights_openvino_model/weights.xml`, jeśli ten eksport jest dostępny.
Podgląd używa Tkintera i działa z `opencv-python-headless`. Odtwarzanie jest
bez dźwięku. Gdy przetwarzanie nie nadąża, podgląd pokazuje najnowszy wynik.

#### Odzyskiwanie ID po zmianie kamery

Jeśli lokalnie jest model `models/vehicle-reid-0001/osnet_ain_x1_0_vehicle_reid.onnx`,
aplikacja używa go domyślnie. W zapisie MP4 i w trybie kamery można go włączyć
przełącznikiem `--vehicle-reid`. W aplikacji `--no-vehicle-reid` go wyłącza.

Program porównuje wygląd auta z próbkami z ostatnich 15 sekund. Przy wyraźnym
dopasowaniu przywraca ID. Po wykrytym cięciu obrazowym albo otwarciu drugiego
filmu w tym samym oknie liczenie kogutów zaczyna się od nowa. Zamknięcie okna
kończy wspólną sesję. Opcja działa także po krótkim zniknięciu auta z kadru.
W JSONL `local_track_id` identyfikuje ślad w aktualnym ujęciu, a `reidentified`
oznacza klatkę, w której przywrócono wcześniejsze `track_id`.

#### Praca na żywo

Podaj numer kamery lokalnej albo adres strumienia RTSP. Program domyślnie używa
CPU, także w aplikacji. Na zintegrowanym GPU model Nano działał wolniej: około
50 ms na klatkę zamiast około 22 ms na CPU. Opcja `--device GPU` nadal wymusza GPU.

```powershell
.\wykryj.cmd --camera 0
.\wykryj.cmd --stream "rtsp://adres-kamery/sciezka"
```

Tryb live wypisuje jeden rekord JSONL na przetworzoną klatkę i nie zapisuje MP4.
Jeśli przetwarzanie nie nadąża, wybiera najnowszą odczytaną klatkę. Pole
`skipped_frames` pokazuje liczbę pominiętych klatek od poprzedniego rekordu,
a `processing_latency_ms` czas od odczytu klatki przez OpenCV do gotowej detekcji.
Ten pomiar nie obejmuje opóźnienia kamery ani sieci. `Ctrl+C` kończy przetwarzanie.
Opcja `--preview` dodaje okno z oznaczeniami w środowisku z OpenCV obsługującym GUI.
Pakiet `opencv-python-headless` z `requirements.txt` działa w trybie JSONL.

#### Opcjonalny model lamp ostrzegawczych

Jeśli masz `models/weights_openvino_model/weights.xml` i odpowiadający mu plik
`weights.bin`, uruchom analizę z dodatkowym detektorem lamp.

```powershell
.\wykryj.cmd ".\filmy\KolumnaAlarmowa.mp4" --beacon-model ".\models\weights_openvino_model\weights.xml" --output-dir ".\wyniki\model-kogutow"
```

Tej samej opcji `--beacon-model` można użyć z `--camera` i `--stream`. Domyślnie
detektor lamp działa na CPU co około `0.4` s, w tle w trybie live. Po dopasowaniu
lampy do dachu pojazdu kod mierzy niebieskie i czerwone błyski również w miejscu
lampy. Dotychczasowe reguły kontrastu działają także dla pojazdów bez dopasowania.
Pole `beacon` w JSONL zawiera klasę lampy, pewność, wiek detekcji oraz pola
`blue_flashing` i `red_flashing` o potwierdzeniu błysków w obszarze lampy.

Pojazd jest oznaczany tylko wtedy, gdy ma włączone sygnały. Radiowóz, karetka
lub wóz strażacki bez kogutów pozostaje zwykłym pojazdem, nawet jeśli model
rozpoznał klasę `emergency vehicle`. Ta klasa jedynie zwiększa czułość. Model
często zmienia etykietę wozu strażackiego lub karetki między `truck`, `car`
i `emergency vehicle`. Po 3 klatkach z etykietą `emergency vehicle` kod przyjmuje
dla tego śladu słabsze niebieskie błyski (kontrast 25 zamiast 65), np. małe
lampy karetki w dzień.

Wagi YOLO26 `.pt` wyeksportuj do statycznego OpenVINO z pakietem Ultralytics.
Pakiet jest potrzebny do eksportu. Skrypt do analizy ładuje już gotowe pliki IR.

```powershell
yolo export model=models/weights.pt format=openvino imgsz=640 half=True
```

Jeśli masz Pythona 3.14, możesz użyć `py -3.14` w poleceniu tworzącym środowisko.
Jeśli `python` otwiera Microsoft Store, użyj launchera `py` albo podaj pełną
ścieżkę do zainstalowanego `python.exe`.

### Linux i macOS

Otwórz terminal w katalogu `backend/`.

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

## Frontend (React + Vite)

Kod Reacta i konfiguracja Nginx są w `frontend/`. Kod Pythona, testy i modele
są w `backend/`. Plik `compose.yaml` znajduje się w katalogu głównym.

### Docker Compose

Uruchom oba kontenery z głównego katalogu repozytorium. Na komputerze z iGPU
lub NPU Intela użyj `./run-intel.sh` (sekcja „Docker na Intel Core Ultra”).

```bash
docker compose up --build -d
```

Otwórz [http://127.0.0.1:8080](http://127.0.0.1:8080). Frontend udostępnia
stronę i przekazuje żądania `/api/` do kontenera z detektorem. Pierwsze
budowanie pobiera zależności i model Nano. Przetworzone filmy są dostępne
do czasu zatrzymania backendu. Oba kontenery zatrzymasz przez `docker compose down`.

### Bez Dockera (Windows, jedną komendą)

Potrzebne są `.venv` (w `backend/` albo w katalogu głównym) i Node.js
(`winget install -e --id OpenJS.NodeJS.LTS`). W katalogu głównym uruchom:

```powershell
.\uruchom.cmd
```

Skrypt przy pierwszym uruchomieniu doinstaluje brakujące zależności. Potem
otworzy dwa okna, z backendem (port 8000) i z frontendem, i otworzy przeglądarkę.
Zamknięcie tych okien zatrzymuje oba serwery.

Ręcznie: w katalogu `backend/` uruchom `python web_api.py`, a w drugim terminalu
w katalogu `frontend/` polecenia `npm ci` i `npm run dev`.

### Analiza na żywo

Wybierz **Upload MP4**. Backend odtwarza film w jego tempie i analizuje go tak
samo jak `wykryj.cmd --app`, z modelem lamp i Re-ID, jeśli ich pliki są
w `backend/models/`. Strona pokazuje bieżące klatki z ramkami przy pojazdach
z aktywnymi sygnałami. Gdy analiza nie nadąża, pomija starsze klatki.
**Pipeline FPS** to liczba przeanalizowanych klatek na sekundę. **Active
vehicles** liczy pojazdy z aktywnymi sygnałami w bieżącej klatce. **Pause**,
**Resume** i **Stop** sterują analizą. **Export JSON** zapisuje dane wszystkich
przeanalizowanych klatek. Naraz działa jedna analiza: nowy film zastępuje
poprzedni.

Endpoint `POST /api/analyses` nadal przetwarza cały film naraz i zwraca gotowe
MP4, ale frontend już z niego nie korzysta.

This template provides a minimal setup to get React working in Vite with HMR and some ESLint rules.

Currently, two official plugins are available:

- [@vitejs/plugin-react](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react) uses [Oxc](https://oxc.rs)
- [@vitejs/plugin-react-swc](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react-swc) uses [SWC](https://swc.rs/)

### React Compiler

The React Compiler is not enabled on this template because of its impact on dev & build performances. To add it, see [this documentation](https://react.dev/learn/react-compiler/installation).

### Expanding the ESLint configuration

If you are developing a production application, we recommend using TypeScript with type-aware lint rules enabled. Check out the [TS template](https://github.com/vitejs/vite/tree/main/packages/create-vite/template-react-ts) for information on how to integrate TypeScript and [`typescript-eslint`](https://typescript-eslint.io) in your project.
