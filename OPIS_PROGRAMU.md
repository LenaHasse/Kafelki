# Kafelki – jak działa cały program

Ten dokument opisuje, co robi program, z jakich części się składa, do czego
służą modele i biblioteki (OpenVINO, DL Streamer i reszta), jakie są tryby
uruchamiania i co robi każda ważna funkcja. Na końcu jest ściąga komend
i słowniczek.

---

## 1. W skrócie

Program ogląda film (plik MP4, kamerę albo strumień RTSP) i w każdej klatce:

1. **znajduje pojazdy** (samochody, ciężarówki, autobusy, motocykle…),
2. **śledzi je** między klatkami, żeby każdy miał swoje ID,
3. **sprawdza, czy mają włączone koguty**, czyli migające niebieskie lub czerwone światła,
4. **rysuje ramki** na obrazie: zwykły pojazd na zielono, pojazd z aktywnymi
   kogutami na niebiesko z napisem „AKTYWNE KOGUTY”, lampę na różowo,
5. **zapisuje wyniki** w JSON/JSONL i (opcjonalnie) film MP4 z ramkami.

**Pojazd uprzywilejowany = pojazd z włączonymi sygnałami.** Radiowóz czy
karetka bez włączonych kogutów jest traktowana jak zwykły pojazd.

Najważniejsza idea: **kogut to światło, które miga**. Jedna klatka nie wystarczy,
bo niebieski może być też niebo, znak albo reklama. Dlatego program patrzy
na zmiany jasności w czasie (impulsy) w okolicy dachu tego samego pojazdu.

---

## 2. Mapa repozytorium

```
Kafelki/
├── backend/                     ← cały Python: detekcja, analiza, serwer
│   ├── detect_vehicles.py       ← SERCE programu: detekcja, śledzenie, koguty, tryby, CLI
│   ├── beacon_detector.py       ← model kogutów (YOLO26) przez OpenVINO
│   ├── vehicle_reid.py          ← Re-ID: rozpoznawanie tego samego auta po wyglądzie
│   ├── video_app.py             ← okienko na komputerze (Tkinter), tryb --app
│   ├── web_api.py               ← serwer HTTP (Flask) dla frontendu
│   ├── dlstreamer_pipeline.py   ← analiza potokiem Intel DL Streamer
│   ├── kafelki_gva.py           ← nasza logika wpięta w DL Streamer (gvapython)
│   ├── diagnose.py              ← sprawdza CPU/GPU/NPU i mierzy szybkość modeli
│   ├── test_emergency_lights.py ← testy automatyczne (23 testy)
│   ├── models/                  ← pliki modeli (koguty, Re-ID)
│   ├── requirements.txt         ← biblioteki Pythona
│   ├── Dockerfile               ← obraz Dockera backendu (na bazie DL Streamera)
│   └── wykryj.cmd               ← uruchamianie na Windowsie
├── frontend/                    ← strona www (React + Vite), w Dockerze serwowana przez Nginx
│   ├── src/App.jsx              ← cała logika strony
│   ├── nginx.conf               ← Nginx: strona + przekazywanie /api do backendu
│   └── Dockerfile
├── compose.yaml                 ← Docker Compose: backend + frontend (CPU)
├── compose.intel.yaml           ← dodatek: iGPU Intela
├── compose.npu.yaml             ← dodatek: NPU Intela
├── run-intel.sh                 ← uruchamianie w Dockerze na Linuxie (wykrywa iGPU/NPU)
├── uruchom.cmd                  ← Windows: backend + frontend jedną komendą (bez Dockera)
├── wykryj.cmd                   ← Windows: skrót do backend\wykryj.cmd
├── filmy/                       ← filmy testowe (nie są w Git)
└── wyniki/                      ← wyniki analiz (nie są w Git)
```

---

## 3. Modele AI – co robią i skąd są

Program używa **trzech** sieci neuronowych. Każda robi co innego.

| Model | Co robi | Wejście → wyjście | Skąd | Plik |
|---|---|---|---|---|
| **Mayaku Street** (Nano lub Medium) | Znajduje obiekty na ulicy; program bierze z nich pojazdy | cała klatka (letterbox 800×800) → ramki + klasa + pewność | pobierany z Hugging Face (`enazif/mayaku-n-det-street`), wersja INT8 dla OpenVINO | cache Hugging Face (pobiera się sam) |
| **Model kogutów** (YOLO26s, nasz) | Znajduje lampy ostrzegawcze (koguty) na obrazie | cała klatka (letterbox 640×640) → ramki lamp, 5 klas | wytrenowany przez zespół (`weights.pt`), wyeksportowany do OpenVINO | `backend/models/weights_openvino_model/weights.xml` + `.bin` |
| **OSNet Vehicle Re-ID** | Zamienia wycinek z autem na „odcisk palca” wyglądu (512 liczb) | wycinek auta 208×208 → wektor 512 cech | Open Model Zoo (`vehicle-reid-0001`) | `backend/models/vehicle-reid-0001/osnet_ain_x1_0_vehicle_reid.onnx` |

### 3.1 Mayaku Street – detektor pojazdów
- Rozpoznaje m.in.: `bicycle, bus, car, construction vehicle, e-scooter,
  emergency vehicle, motorcycle, three-wheeler, trailer, train, truck`.
  Program zostawia tylko te klasy (`VEHICLE_CLASSES`).
- **Nano** (domyślny) jest szybki; **Medium** (`--model medium`) dokładniejszy, ale wolniejszy.
- Działa **na każdej klatce**, więc to on decyduje o FPS (ok. 22–30 ms na klatkę na CPU).
- Klasa `emergency vehicle` **nie oznacza** pojazdu jako uprzywilejowanego. Służy tylko
  jako podpowiedź: po 3 klatkach z tą etykietą program szuka u tego pojazdu
  słabszych błysków (patrz punkt 5.6).
- Biblioteka `mayaku` sama przygotowuje obraz i dekoduje wyniki sieci (w PyTorchu).
  Dlatego potrzebny jest PyTorch i dlatego tego modelu nie da się po prostu
  wrzucić do `gvadetect` w DL Streamerze.

### 3.2 Model kogutów (YOLO26s)
- Klasy: `ambulance_small_beacon`, `firetruck_flash_beacon`,
  `firetruck_small_beacon`, `flat_beacon`, `long_beacon`.
- Eksport „end-to-end”: wyjście `[1, N, 6]` = `x1, y1, x2, y2, pewność, klasa`
  (bez osobnego NMS).
- Działa **co 0,4 s**, nie na każdej klatce (oszczędność czasu). Znaleziona lampa
  jest przypisywana do pojazdu, jeśli leży w pasie jego dachu, i pamiętana do 1 s.
- Sam fakt znalezienia lampy **nie wystarczy**: program sprawdza, czy w miejscu tej
  lampy jasność faktycznie miga (punkt 5.5).
- Do eksportu z `weights.pt`: `yolo export model=models/weights.pt format=openvino imgsz=640 half=True`.

### 3.3 OSNet Vehicle Re-ID
- Gdy auto zniknie (np. zasłonięte) albo zmieni się ujęcie kamery, zwykłe śledzenie
  traci je i nadaje nowe ID. Re-ID porównuje **wygląd** nowego auta z autami widzianymi
  w ostatnich 15 s i, jeśli są wyraźnie podobne (podobieństwo ≥ 0,82 i przewaga ≥ 0,08
  nad drugim kandydatem), **przywraca stare ID**.
- Liczone w tle, najwyżej jedna próbka naraz, żeby nie spowalniać.
- Domyślnie włączone w aplikacji (`--app`) i na stronie, w innych trybach przez `--vehicle-reid`.

---

## 4. Biblioteki i narzędzia – do czego służą

| Narzędzie | Do czego jest w tym projekcie |
|---|---|
| **OpenVINO** (Intel) | Silnik, który **uruchamia sieci neuronowe** na sprzęcie: CPU, GPU (iGPU Intela) albo NPU (akcelerator AI w Core Ultra). Wszystkie trzy modele liczą się przez OpenVINO. Format modeli OpenVINO to IR: plik `.xml` (budowa sieci) + `.bin` (wagi). OpenVINO wczytuje też bezpośrednio `.onnx` (Re-ID). |
| **CPU / GPU / NPU** | Urządzenia, na których OpenVINO może liczyć. CPU działa wszędzie. GPU = zintegrowana karta Intela. NPU = osobny, energooszczędny układ do AI w Intel Core Ultra. Wybór: flagi `--device`, `--beacon-device`, `--reid-device` albo zmienne `KAFELKI_*`. Na tym komputerze z AMD działa tylko CPU. |
| **INT8 / FP16 / FP32** | Precyzja liczb w modelu. INT8 i FP16 są mniejsze i szybsze, FP32 najdokładniejsze. Mayaku jest w INT8, model kogutów w FP16. |
| **DL Streamer** (Intel) | Zestaw elementów do **GStreamera**, które robią AI na wideo: `gvadetect` (detekcja), `gvatrack` (śledzenie), `gvapython` (własny kod Pythona), `gvawatermark` (rysowanie), `gvafpscounter` (pomiar FPS). Zaleta: dekodowanie, AI i kodowanie w jednym potoku, na iGPU/NPU bez kopiowania klatek. U nas w `dlstreamer_pipeline.py`. |
| **GStreamer** | Biblioteka do przetwarzania wideo jako „potok” klocków połączonych `!` (źródło → dekoder → … → zapis). DL Streamer to klocki AI do GStreamera. |
| **VA-API** (`vah264dec`, `vah264enc`) | Sprzętowe dekodowanie i kodowanie H.264 na iGPU Intela. Odciąża CPU. Dostępne tylko na komputerze z iGPU Intela. |
| **PyTorch** | Potrzebny bibliotece `mayaku` do dekodowania wyników detektora pojazdów (ograniczony do 4 wątków, żeby nie kłócił się z OpenVINO o rdzenie). Nie trenujemy nic w tym programie. |
| **OpenCV** (`cv2`) | Czytanie filmów i kamer, operacje na obrazie (kolory, wycinki), rysowanie ramek i napisów, kodowanie JPEG. |
| **NumPy** | Obliczenia na pikselach (poziomy niebieskiego i czerwonego, maski). |
| **FFmpeg** | Zapis wynikowego MP4 (H.264) w trybie analizy pliku. |
| **Hugging Face Hub** | Pobieranie modelu Mayaku przy pierwszym uruchomieniu (potem z cache, bez internetu). |
| **Tkinter** | Okienko aplikacji desktopowej (`--app`). |
| **Flask** + **Gunicorn** | Serwer HTTP backendu dla strony (`web_api.py`). Gunicorn to serwer produkcyjny w Dockerze. |
| **React** + **Vite** | Strona www. React = interfejs, Vite = serwer deweloperski i budowanie strony. |
| **Nginx** | W Dockerze: serwuje gotową stronę i przekazuje `/api/…` do backendu. |
| **Docker** + **Docker Compose** | Zamyka wszystko (z zależnościami i sterownikami) w kontenerach; jedno polecenie uruchamia backend i frontend tak samo na każdym komputerze. |
| **WSL** | Linux (Ubuntu) wbudowany w Windowsa – u nas do uruchamiania Dockera na Windowsie. |

---

## 5. Jak program wykrywa koguty – krok po kroku

To się dzieje **dla każdej klatki** w klasie `EmergencyLightTracker` (`detect_vehicles.py`).

```
klatka
  │
  ├─1─► Mayaku: ramki pojazdów ────────────────► VehicleDetector.detect
  ├─2─► usunięcie duplikatów ramek ────────────► remove_duplicate_vehicle_boxes
  ├─3─► śledzenie (przypisanie ID) ────────────► EmergencyLightTracker.update
  ├─4─► pas dachu każdego pojazdu ─────────────► roof_band
  ├─5─► poziom niebieskiego / czerwonego ──────► blue_roof_levels / red_roof_levels
  ├─6─► liczenie impulsów (mignięć) w czasie ──► ContrastFlashSignal
  ├─7─► model kogutów co 0,4 s + błyski lampy ─► BeaconSupport
  ├─8─► Re-ID: przywrócenie ID ─────────────────► VehicleReID
  ├─9─► rysowanie ramek ───────────────────────► annotate
  └─10► zapis JSON ─────────────────────────────► create_output_json
```

### 5.1 Detekcja pojazdów
`VehicleDetector.detect(frame)` zwraca listę pojazdów: `box_2d` (ramka
`[lewo, góra, prawo, dół]` w pikselach), `vehicle_class`, `confidence`.
Próg pewności `--conf` (domyślnie 0,4).

### 5.2 Duplikaty
Model czasem zwraca dla jednego auta dwie prawie identyczne ramki (np. „truck” i
„emergency vehicle”). Jeśli ramki pokrywają się w ≥ 85% (IoU), zostaje ta pewniejsza.
Etykieta „emergency vehicle” z usuniętej ramki jest przenoszona na tę, która zostaje.

### 5.3 Śledzenie
Każda ramka jest łączona z ramką z poprzedniej klatki, z którą najbardziej się
pokrywa (IoU ≥ 0,25). Tak powstaje **track** (ślad) z ID. Track znika po 0,35 s
bez wykrycia. Każdy track pamięta historię błysków – dlatego śledzenie jest kluczowe.

### 5.4 Pas dachu i poziom koloru
Koguty są na dachu, więc program patrzy tylko na **pas dachu**: od 20% wysokości
auta nad ramką do 15% wysokości w głąb ramki (`roof_band`).
- **Niebieski** (`blue_pixel_strength`): piksel liczy się, gdy niebieski ≥ 170 i
  niebieski − czerwony ≥ 22. Pas jest dzielony na 3 kolumny (lewo, środek, prawo);
  dla każdej liczony jest „poziom” = średnia 12 najmocniejszych pikseli.
- **Czerwony** (`red_pixel_strength`): czerwony ≥ 150 i czerwony − niebieski ≥ 12;
  liczony osobno na lewej i prawej połowie dachu (z przerwą na środku). Tylko dla
  `car`, `truck`, `emergency vehicle` o szerokości ≥ 40 px. Obszary zasłonięte przez
  inne pojazdy są pomijane.

### 5.5 Impulsy, czyli „czy to miga”
`ContrastFlashSignal` śledzi poziom w czasie i liczy **wzrosty**: poziom musi
skoczyć o co najmniej X względem ostatniego minimum, potem opaść o X, potem znów
wzrosnąć… Wzrost liczy się jako impuls, jeśli od poprzedniego minęło ≥ 0,12 s.

| Kolor | Wymagany skok (kontrast) | Impulsy w ciągu 2 s | Dodatkowo |
|---|---|---|---|
| Niebieski | 65 | 3 | w dowolnej z 3 kolumn |
| Niebieski, pojazd rozpoznany jako „emergency vehicle” | **25** | 3 | etykieta w ≥ 3 klatkach tego tracku |
| Czerwony | 45 (i poziom ≥ 55) | 2 | po **obu** stronach dachu |

Dzięki temu stałe niebieskie niebo, znak czy niebieskie auto **nie** są kogutami
(nie migają), a błyskające lampy – są.

### 5.6 Model kogutów i jego błyski
`BeaconSupport` uruchamia model kogutów co 0,4 s (w tle, żeby nie blokować).
Znalezioną lampę przypisuje do pojazdu, na którego dachu leży (`match_beacons`),
i zapamiętuje jej położenie względem auta. Potem na **każdej** klatce mierzy
poziom niebieskiego i czerwonego dokładnie w miejscu lampy (`beacon_levels`)
i też liczy impulsy. Lampa → różowa ramka na obrazie.

### 5.7 Re-ID
`VehicleReID.update` przypisuje trackom **globalne ID**. Wykrywa też cięcia
obrazu (`is_scene_cut`) – wtedy śledzenie startuje od nowa, ale Re-ID może
odzyskać ID po wyglądzie. Historia błysków po cięciu i tak jest kasowana.

### 5.8 Wynik dla pojazdu
- `emergency_lights_active`: `true`, jeśli wykryto migające światła,
- `emergency_light_colors`: `["blue"]`, `["red"]` albo `["blue", "red"]`,
- `track_id`: ID pojazdu (przy włączonym Re-ID przez pierwsze chwile może być `null`,
  dopóki Re-ID nie zdecyduje, czy to auto już widziane).

---

## 6. Tryby uruchamiania (pipeline'y)

Wszystkie tryby używają tej samej logiki z punktu 5. Różnią się źródłem obrazu,
tempem i tym, gdzie trafia wynik.

### 6.1 Zdjęcie
```
zdjęcie → detekcja pojazdów → ramki → PNG + JSON
```
`wykryj.cmd zdjecie.jpg` (funkcja `process_image`). **Koguty nie są wykrywane** –
z jednej klatki nie da się stwierdzić migania. Tylko pojazdy.

### 6.2 Plik MP4 (analiza całości)
```
MP4 → każda klatka po kolei → analiza → FFmpeg (MP4 z ramkami) + JSONL
```
`wykryj.cmd film.mp4` (funkcja `process_video`). Analizuje **każdą** klatkę,
tak szybko, jak pozwala komputer (może być wolniej lub szybciej niż film).
Wynik: `wyniki/<nazwa>_vehicles.mp4` i `.jsonl`. Model kogutów tylko z
`--beacon-model`, Re-ID tylko z `--vehicle-reid`.

### 6.3 Aplikacja okienkowa (`--app`)
```
MP4 ─► PacedVideo (tempo filmu) ─► wątek czytający ─► najnowsza klatka ─► analiza ─► okno Tkinter
```
`wykryj.cmd --app [film.mp4]` (funkcje `process_live` + `run_video_app`).
Film leci w **czasie rzeczywistym**. Jeśli analiza nie nadąża, starsze klatki
są pomijane (bierze zawsze najnowszą). Model kogutów i Re-ID włączone domyślnie.
Na dole: FPS, liczba pojazdów, „Aktywne koguty TAK/NIE”.

### 6.4 Kamera / strumień na żywo
`wykryj.cmd --camera 0` albo `--stream rtsp://…` – jak `--app`, ale źródłem jest
kamera; wynik to linie JSON na ekranie (`--preview` pokazuje okno).

### 6.5 Strona www – analiza na żywo (główny tryb dla użytkownika)
```
przeglądarka ──Upload MP4──► Flask (web_api.py) ──► LiveSession: process_live w tempie filmu
     ▲                                                   │
     ├──── /stream: klatki JPEG z ramkami (MJPEG) ◄──────┤
     └──── /state co 250 ms: FPS, pojazdy, koguty ◄──────┘
```
- Frontend wysyła film, backend odtwarza go w tempie filmu i analizuje jak `--app`.
- Obraz trafia do przeglądarki jako **MJPEG** (ciąg obrazków JPEG w jednym połączeniu).
- Na stronie ramki mają **tylko pojazdy z aktywnymi kogutami** (z procentem pewności);
  zwykłe pojazdy nie są obrysowywane, żeby obraz był czytelny.
- Kafelki: **Pipeline FPS** (ile klatek/s analizowane), **Active vehicles**
  (pojazdy z kogutami w bieżącej klatce), **Flashing lights** (Yes/No).
- Przyciski: Pause/Resume, Stop, Export JSON. Zamknięcie karty zatrzymuje analizę.
- Naraz działa jedna analiza; nowy film zastępuje poprzedni.

Uruchomienie bez Dockera: `.\uruchom.cmd` (Windows). W Dockerze: `./run-intel.sh`.

### 6.6 DL Streamer
```
filesrc ─► decodebin3 ─► videoconvert(BGR) ─► gvadetect (model kogutów, co 12 klatek)
        ─► gvapython (kafelki_gva.py: Mayaku + logika błysków + rysowanie + JSONL)
        ─► gvafpscounter ─► H.264 (vah264enc/openh264enc) ─► mp4mux ─► plik
```
`./run-intel.sh dlstreamer filmy/film.mp4 [--beacon-device GPU|NPU] [--device …]`.
- **Przez DL Streamer idzie:** dekodowanie (na iGPU, jeśli jest), model kogutów
  (`gvadetect`), pomiar FPS, kodowanie MP4.
- **W Pythonie (gvapython):** detektor Mayaku, śledzenie i logika błysków.
- Wynik zgodny z innymi trybami (KolumnaAlarmowa: 88,3% klatek z kogutami vs 88,4%).
- Strona www jeszcze **nie** używa tego potoku.

### 6.7 Docker
```
compose.yaml          → backend (obraz DL Streamera + Python) + frontend (Nginx)
+ compose.intel.yaml  → przekazanie iGPU (/dev/dri) i grupy render
+ compose.npu.yaml    → przekazanie NPU (/dev/accel)
```
`run-intel.sh` sam sprawdza, czy komputer ma iGPU/NPU, i dokłada odpowiednie pliki.
Strona: http://127.0.0.1:8080.

---

## 7. Ściąga komend

### Windows, bez Dockera (w folderze projektu, PowerShell)
| Komenda | Co robi |
|---|---|
| `.\uruchom.cmd` | Strona www: backend + frontend, otwiera przeglądarkę |
| `.\wykryj.cmd --app` | Aplikacja okienkowa, wybór filmu |
| `.\wykryj.cmd --app ".\filmy\film.mp4"` | Aplikacja z konkretnym filmem |
| `.\wykryj.cmd ".\filmy\film.mp4" --beacon-model ".\backend\models\weights_openvino_model\weights.xml"` | Analiza całego pliku do `backend\wyniki\` |
| `.\wykryj.cmd zdjecie.jpg` | Pojazdy na zdjęciu |
| `.\wykryj.cmd --camera 0 --preview` | Kamera na żywo z oknem |
| `.\.venv\Scripts\python.exe -m unittest test_emergency_lights` (w `backend\`) | Testy |

### Linux / WSL, Docker (w folderze projektu)
| Komenda | Co robi |
|---|---|
| `./run-intel.sh` | Buduje i uruchamia stronę: http://127.0.0.1:8080 |
| `./run-intel.sh down` | Zatrzymuje |
| `./run-intel.sh logs -f` | Logi na żywo |
| `./run-intel.sh diagnose [film.mp4]` | Czy kontener widzi iGPU/NPU, pomiar modeli, zalecane urządzenia |
| `./run-intel.sh dlstreamer film.mp4 [opcje]` | Analiza potokiem DL Streamer → `wyniki/` |
| `./run-intel.sh test` | Testy w kontenerze |

### Najważniejsze opcje `detect_vehicles.py` / `wykryj.cmd`
| Opcja | Znaczenie | Domyślnie |
|---|---|---|
| `--app` | Okno z analizą na żywo | – |
| `--camera N` / `--stream URL` | Źródło na żywo | – |
| `--preview` | Okno podglądu dla kamery/strumienia | wył. |
| `--model nano\|medium` | Wielkość detektora pojazdów | nano |
| `--conf 0..1` | Próg pewności detektora pojazdów | 0,4 |
| `--device CPU\|GPU\|NPU` | Urządzenie detektora pojazdów | CPU |
| `--beacon-model plik.xml` | Włącza model kogutów (w `--app` ładowany sam) | – |
| `--beacon-device`, `--beacon-conf`, `--beacon-interval` | Urządzenie, próg (0,25), odstęp (0,4 s) modelu kogutów | CPU |
| `--vehicle-reid` / `--no-vehicle-reid` | Re-ID (w `--app` domyślnie wł.) | – |
| `--reid-model`, `--reid-device` | Plik i urządzenie Re-ID | CPU |
| `--blue-contrast` / `--no-blue-contrast` | Metoda wykrywania niebieskiego: kontrast w czasie (domyślna) albo starsza metoda kolorów | wł. |
| `--output-dir` | Folder wyników | `wyniki` |

### Opcje `dlstreamer_pipeline.py`
`--output plik.mp4`, `--json plik.jsonl`, `--device` (Mayaku), `--beacon-device`
(gvadetect), `--beacon-conf`, `--beacon-interval` (w klatkach, domyślnie 12),
`--realtime` (bez zapisu: w tempie filmu), `--print-pipeline` (tylko pokaż potok).

### Zmienne środowiskowe (plik `.env` dla Dockera)
`KAFELKI_DEVICE`, `KAFELKI_BEACON_DEVICE`, `KAFELKI_REID_DEVICE` = `CPU`/`GPU`/`NPU`.
`./run-intel.sh diagnose` podpowiada najszybsze.

---

## 8. Funkcje i klasy – co do czego

### `backend/detect_vehicles.py`
| Funkcja / klasa | Rola |
|---|---|
| `download_model` | Pobiera Mayaku (Nano/Medium, INT8) z Hugging Face |
| `tune_mayaku_runtime` | Kompiluje Mayaku na wybranym urządzeniu z niskim opóźnieniem; ogranicza wątki PyTorcha (bez tego `--device` było ignorowane, a klatka trwała ~34 zamiast ~22 ms) |
| `VehicleDetector` | Detektor pojazdów: `detect(frame)` → lista pojazdów |
| `box_iou` | Jak bardzo dwie ramki się pokrywają (0–1) |
| `remove_duplicate_vehicle_boxes` | Usuwa podwójne ramki jednego auta |
| `emergency_class_confidence` | Pewność etykiety „emergency vehicle” (także z usuniętego duplikatu) |
| `roof_band` | Wylicza pas dachu pojazdu |
| `match_beacons` | Przypisuje lampy z modelu kogutów do pojazdów |
| `BeaconSupport` | Uruchamia model kogutów co 0,4 s, pamięta lampy, liczy ich błyski |
| `blue_pixel_strength`, `red_pixel_strength` | Siła niebieskiego/czerwonego dla pikseli |
| `strong_blue_level` | Średnia 12 najmocniejszych pikseli = „poziom” |
| `blue_roof_levels`, `red_roof_levels` | Poziomy na dachu (3 kolumny / 2 strony) |
| `beacon_levels`, `project_beacon_box` | Poziomy w miejscu lampy; jej ramka w pikselach |
| `blue_light_regions`, `FlashSignal` | Starsza metoda niebieskiego (`--no-blue-contrast`) |
| `ContrastFlashSignal` | Liczy impulsy (mignięcia) z poziomów w czasie |
| `VehicleTrack` | Dane jednego śledzonego pojazdu: ramka, sygnały, etykiety „emergency” |
| `EmergencyLightTracker` | Główna pętla na klatkę (punkt 5) |
| `visible_flash_box` | Różowa ramka widocznego błysku, gdy model kogutów nic nie dał |
| `annotate` | Rysuje ramki i napisy (`emergency_only` = tylko pojazdy z kogutami) |
| `draw_json_overlay` | Napisy z podsumowaniem w rogu obrazu (aplikacja okienkowa) |
| `create_output_json` | Rekord JSON dla klatki |
| `process_image`, `process_video`, `process_live` | Tryby: zdjęcie, cały plik, na żywo |
| `main` | Obsługa opcji wiersza poleceń i wybór trybu |

### Pozostałe pliki backendu
| Plik → element | Rola |
|---|---|
| `beacon_detector.py` → `BeaconDetector` | Model kogutów: letterbox 640×640, OpenVINO, przeliczenie ramek na piksele klatki |
| `vehicle_reid.py` → `VehicleAppearanceModel` | OSNet: wycinek auta → wektor 512 cech |
| `vehicle_reid.py` → `VehicleReID` | Galeria wyglądów, dopasowanie, przywracanie ID, wykrywanie cięć |
| `video_app.py` → `PacedVideo` | Odczyt filmu w tempie jego FPS, z pauzą |
| `video_app.py` → `run_video_app` | Okno Tkinter, przyciski, wyświetlanie klatek |
| `web_api.py` → `LiveSession` | Jedna analiza na żywo: wątek, ostatnia klatka, statystyki, MJPEG |
| `web_api.py` → `live_detectors` | Ładuje modele (z urządzeniami z `KAFELKI_*`) |
| `dlstreamer_pipeline.py` | Buduje i uruchamia potok GStreamera; `prepare_beacon_model` ustawia w kopii modelu `model_type=yolo_v26`, żeby `gvadetect` umiał go odczytać |
| `kafelki_gva.py` → `EmergencyAnalysis` | Kod wpięty w `gvapython`: bierze lampy z `gvadetect`, robi resztę analizy |
| `diagnose.py` | Sprawdza `/dev/dri`, `/dev/accel`, urządzenia OpenVINO, elementy GStreamera, mierzy modele, licznik pracy NPU |

### Frontend `frontend/src/App.jsx`
Wysyła film (`POST /api/live`), pokazuje obraz z `/stream`, co 250 ms pyta
`/state` i odświeża kafelki, obsługuje Pause/Resume/Stop i Export JSON.

---

## 9. API backendu (`web_api.py`)

| Metoda i adres | Co robi |
|---|---|
| `GET /api/health` | Czy backend działa + na jakich urządzeniach liczą modele |
| `POST /api/live` (treść: plik MP4) | Startuje analizę na żywo, zwraca `id` i `stream_url` |
| `GET /api/live/<id>/stream` | Obraz na żywo (MJPEG) |
| `GET /api/live/<id>/state` | Status (`loading`, `running`, `paused`, `finished`, `stopped`, `error`), FPS, czas, pojazdy, koguty |
| `POST /api/live/<id>/pause` · `/resume` · `/stop` | Sterowanie |
| `GET /api/live/<id>/records` | Dane wszystkich przeanalizowanych klatek (Export JSON) |
| `POST /api/analyses` (MP4) | Starszy tryb: analiza całego pliku, zwraca gotowe MP4 i dane (frontend już go nie używa) |
| `GET /api/analyses/<id>/video` | Gotowe MP4 z trybu powyżej |

---

## 10. Format wyników

**Analiza pliku (`*_vehicles.jsonl`, jedna linia = jedna klatka):**
```json
{"emergency_active": true, "vehicles": [{"confidence": 0.91, "box_2d": [412, 242, 651, 440]}]}
```

**Na żywo / strona (`Export JSON`):**
```json
{
  "pipeline_fps": 29.8, "video_fps": 29.97,
  "frames": [{
    "frame_index": 120, "timestamp_s": 4.0, "skipped_frames": 0,
    "processing_latency_ms": 24.7, "emergency_active": true,
    "vehicles": [{"track_id": 3, "vehicle_class": "car", "confidence": 0.9,
                  "box_2d": [412, 242, 651, 440],
                  "emergency_lights_active": true, "emergency_light_colors": ["blue"]}]
  }]
}
```
- `box_2d` = `[lewo, góra, prawo, dół]` w pikselach,
- `emergency_active` = czy w klatce jest choć jeden pojazd z aktywnymi kogutami,
- `skipped_frames` = ile klatek pominięto, bo analiza nie nadążała,
- `processing_latency_ms` = czas od odczytu klatki do wyniku.

---

## 11. Ustawienia do strojenia (stałe na górze `detect_vehicles.py`)

| Stała | Wartość | Co zmienia |
|---|---|---|
| `BLUE_FLASH_CONTRAST` | 65 | Jak mocno musi „mignąć” niebieski (mniej = czulej, więcej fałszywych alarmów) |
| `EMERGENCY_BLUE_FLASH_CONTRAST` | 25 | To samo dla pojazdów rozpoznanych jako „emergency vehicle” |
| `EMERGENCY_TRACK_LABELS` | 3 | Ile klatek z etykietą „emergency vehicle”, zanim włączy się czulszy próg |
| `BLUE_CONTRAST_MIN_PULSES` | 3 | Ile mignięć niebieskiego w 2 s |
| `RED_FLASH_CONTRAST` / `RED_FLASH_FLOOR` | 45 / 55 | Siła mignięcia czerwonego / minimalna jasność |
| `FLASH_MIN_PULSES` | 2 | Ile mignięć czerwonego w 2 s |
| `FLASH_WINDOW_S` | 2,0 s | Okno, w którym liczą się mignięcia |
| `RED_MIN_VEHICLE_WIDTH` | 40 px | Mniejsze pojazdy nie są sprawdzane na czerwone |
| `ROOF_MARGIN_ABOVE` / `ROOF_DEPTH_INSIDE` | 0,20 / 0,15 | Wysokość pasa dachu nad i w ramce |
| `TRACK_MAX_GAP_S` / `TRACK_MIN_IOU` | 0,35 s / 0,25 | Kiedy track znika / jak mocno ramki muszą się pokrywać |
| `BEACON_MAX_AGE_S` | 1,0 s | Jak długo pamiętana jest lampa z modelu kogutów |

Po każdej zmianie uruchom testy.

---

## 12. Ograniczenia i znane problemy

- **Zdjęcie:** koguty nie są wykrywane (brak informacji o miganiu).
- **Małe lub dalekie koguty w dzień** (np. wozy strażackie w `filmik5.mp4`) bywają
  niewykrywane: błysk jest za słaby, a model kogutów ich nie widzi. Pomoże douczenie
  modelu kogutów na podobnych nagraniach.
- **Model kogutów** na niektórych filmach (np. dashcam z Niemiec) nie znajduje lamp.
- **DL Streamer** obejmuje dekodowanie, model kogutów i kodowanie; detektor pojazdów
  jest jeszcze w Pythonie, a strona www nie używa tego potoku.
- **iGPU i NPU** – przygotowane, ale nieprzetestowane na sprzęcie Intela (tylko CPU
  na komputerze z AMD). `./run-intel.sh diagnose` na Intelu to pokaże.
- **Zapas czasu:** detektor pojazdów zajmuje prawie cały czas klatki przy 30 FPS;
  na słabszym sprzęcie część klatek będzie pomijana.
- **WSL:** po zamknięciu ostatniego terminala Ubuntu Windows wyłącza Dockera.

---

## 13. Słowniczek

| Pojęcie | Znaczenie |
|---|---|
| **Kogut** | Lampa ostrzegawcza pojazdu uprzywilejowanego |
| **Klatka** | Pojedynczy obraz filmu (30 klatek = 1 s przy 30 FPS) |
| **FPS** | Klatki na sekundę |
| **Ramka (bounding box)** | Prostokąt wokół obiektu |
| **Pewność (confidence)** | Jak bardzo model jest pewny wykrycia (0–1) |
| **IoU** | Pokrycie dwóch ramek (0 = rozłączne, 1 = identyczne) |
| **Track** | Ten sam pojazd śledzony przez wiele klatek |
| **Re-ID** | Rozpoznanie tego samego pojazdu po wyglądzie |
| **Impuls** | Jedno mignięcie: skok jasności w górę po spadku |
| **Letterbox** | Zmniejszenie obrazu z zachowaniem proporcji i dopełnieniem pasami |
| **Inferencja** | Uruchomienie sieci neuronowej na danych |
| **IR (`.xml` + `.bin`)** | Format modelu OpenVINO |
| **ONNX** | Uniwersalny format modeli sieci neuronowych |
| **iGPU** | Karta graficzna wbudowana w procesor |
| **NPU** | Układ do AI w procesorze (Intel AI Boost w Core Ultra) |
| **MJPEG** | Film jako ciąg obrazków JPEG – używany do podglądu na żywo |
| **Potok (pipeline)** | Ciąg kroków przetwarzania, przez które przechodzi każda klatka |
| **Kontener / obraz Dockera** | Zamknięte środowisko z programem i wszystkimi zależnościami |
