# 🌌 Csillagkép-azonosító és -rajzoló
### *Constellation Finder / AR Sky Drawer*

![Platform](https://img.shields.io/badge/platform-Android-3DDC84?logo=android&logoColor=white)
![Kotlin](https://img.shields.io/badge/Kotlin-1.9+-7F52FF?logo=kotlin&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.12-5C3EE8?logo=opencv&logoColor=white)
![TensorFlow Lite](https://img.shields.io/badge/TensorFlow%20Lite-on--device-FF6F00?logo=tensorflow&logoColor=white)
![CameraX](https://img.shields.io/badge/CameraX-live%20preview-4285F4?logo=google&logoColor=white)
![Python](https://img.shields.io/badge/Python-training-3776AB?logo=python&logoColor=white)
![Status](https://img.shields.io/badge/status-egyetemi%20projekt-blue)

> 📱 Egy egyszerű Android alkalmazás, amely a telefon **élő kameraképén** (vagy egy feltöltött fotón) **megkeresi a csillagokat**, **felismeri a látható csillagképet** egy könnyűsúlyú neurális hálóval, majd **valós időben rárajzolja** a csillagkép vonalait és nevét a képre.

A projekt egy hallgatói mobilprogramozás / képfeldolgozás / mesterséges intelligencia kurzus keretében készül. Célja, hogy egyetlen, jól követhető pipeline-ban mutassa be a **klasszikus képfeldolgozás (OpenCV)**, a **mélytanulás (CNN)** és a **mobilos vizualizáció (AR overlay)** együttműködését.

---

## 📑 Tartalomjegyzék

1. [Főbb funkciók](#-főbb-funkciók)
2. [Rendszerarchitektúra és működés](#-rendszerarchitektúra-és-működés)
3. [A választott MI-modell és indoklása](#-a-választott-mi-modell-és-indoklása)
4. [Technológiai stack](#-technológiai-stack)
5. [Adathalmazok és betanítás](#-adathalmazok-és-betanítás)
6. [Eredmények](#-eredmények-aktuális-modell)
7. [Projektstruktúra](#-projektstruktúra)
8. [Telepítés és futtatás](#-telepítés-és-futtatás)
9. [Korlátok és ismert problémák](#-korlátok-és-ismert-problémák)
10. [Jövőbeli fejlesztési lehetőségek](#-jövőbeli-fejlesztési-lehetőségek)
11. [Csapat](#-csapat)
12. [Hivatkozások](#-hivatkozások)

---

## ✨ Főbb funkciók

- 📷 **Élő kamerakép feldolgozása** – CameraX alapú előnézet, képkockánkénti elemzés a háttérszálon.
- 🖼️ **Fotó mód** – galériából kiválasztott, korábban készített égboltfotó elemzése.
- ⭐ **Csillagdetektálás OpenCV-vel** – szürkeárnyalatosítás, zajszűrés, thresholding és kontúrkeresés alapján a legfényesebb pontok koordinátáinak kinyerése.
- 🧠 **Csillagkép-felismerés on-device MI-vel** – TensorFlow Lite modell, internetkapcsolat nélkül, néhány tíz ms alatt.
- ✏️ **AR-szerű rajzolás** – a felismert csillagkép vonalainak és nevének ráillesztése a detektált csillagokra, az élő kép fölé rajzolva.
- 📊 **Bizonyossági szint megjelenítése** – a modell top-1 predikciója százalékos értékkel, a detektált csillagok számával és a feldolgozási idővel.
- 🌙 **Éjszakai mód** – sötét, piros árnyalatú felület, hogy ne rontsa a szem sötéthez szokását.
- 📱 **iOS-stílusú felület** – a Kamera alkalmazás mintájára: teljes képernyős kép, áttetsző „pill” az eredménnyel, sárga ÉLŐ · FOTÓ módváltó, fehér exponálógomb villanással, kerek galéria- és éjszakai gomb, expozíció-csúszkára emlékeztető érzékenység-állító, haptikus visszajelzés és iOS sötét mód színpaletta.
- 🎚️ **Állítható érzékenység** – automatikus küszöb, vagy csúszkával kézzel állítható threshold-érték különböző fényszennyezettségű égboltokhoz.
- 💾 **Pillanatkép mentése** – az exponálógombbal a kirajzolt csillagképes kép a galériába menthető.

**Támogatott csillagképek (első verzió):**

| Csillagkép | Latin név | Jellemző forma |
|---|---|---|
| 🏹 Orion | *Orion* | Három „övcsillag” + négyszög |
| 🐻 Göncölszekér | *Ursa Major* (aszterizmus) | Merítőkanál / szekér |
| 👑 Kassziopeia | *Cassiopeia* | „W” / „M” alak |
| 🫖 Nyilas | *Sagittarius* | „Teáskanna” aszterizmus |

---

## 🏗️ Rendszerarchitektúra és működés

```
┌──────────────┐    ┌─────────────────────────┐    ┌──────────────────────┐    ┌───────────────────────┐
│  📷 CameraX  │───▶│ 1️⃣ OpenCV képfeldolgozás │───▶│ 2️⃣ TFLite osztályozás │───▶│ 3️⃣ Vizualizáció (AR) │
│  élő kép /   │    │  gray → blur → thresh   │    │  CNN → csillagkép     │    │  csillagok összekötése│
│  fotó        │    │  → kontúrok → (x,y,I)   │    │  + bizonyosság        │    │  + név a képre        │
└──────────────┘    └─────────────────────────┘    └──────────────────────┘    └───────────────────────┘
                              │                                                          ▲
                              └──────────── csillagkoordináták listája ──────────────────┘
```

### 0️⃣ Élő kép bekérése

A felhasználó a telefon kameráját a csillagos égboltra irányítja. A **CameraX** `Preview` use case jeleníti meg az élő képet, az `ImageAnalysis` use case pedig `STRATEGY_KEEP_ONLY_LATEST` stratégiával adja át a képkockákat elemzésre – így ha a feldolgozás lassabb, mint a kamera, a régi képkockák egyszerűen eldobódnak, és az alkalmazás nem „akad be”. Az elemzés kb. 2–5 FPS-sel fut, ami csillagképekhez bőven elég (az égbolt lassan mozog).

> 💡 Éjszakai fotózáshoz érdemes kézzel megnövelni az expozíciós időt / ISO-t (Camera2 Interop), mert az automata expozíció sötét égbolton gyakran túl rövid.

### 1️⃣ Képfeldolgozás – csillagok megkeresése (OpenCV)

A cél: a fekete háttérből kiemelni a fényes pontokat, és visszaadni a koordinátáikat.

| # | Lépés | OpenCV hívás | Miért? |
|---|---|---|---|
| 1 | Szürkeárnyalatosítás | `Imgproc.cvtColor(src, gray, COLOR_RGBA2GRAY)` | A csillagoknál csak a fényesség számít, a szín nem. |
| 2 | Zajszűrés | `Imgproc.GaussianBlur(gray, blur, Size(5,5), 0)` | Kiszűri a szenzorzajt és az egypixeles „hot pixeleket”. |
| 3 | Háttérlevonás *(opcionális)* | `morphologyEx(..., MORPH_TOPHAT, ...)` | Eltünteti a fényszennyezés okozta egyenetlen, világos háttérgradienst. |
| 4 | Küszöbölés | `Imgproc.threshold(tophat, bin, T, 255, THRESH_BINARY)` | Bináris maszk: csillag = fehér, ég = fekete. Automatikus módban `T = átlag + 3·szórás`, [28; 200] közé szorítva; a felületen kézzel is állítható. |
| 5 | Morfológiai nyitás | `Imgproc.morphologyEx(bin, bin, MORPH_OPEN, kernel)` | Eltávolítja a megmaradt apró zajfoltokat. |
| 6 | Kontúrkeresés | `Imgproc.findContours(bin, contours, ..., RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)` | Minden fehér folt egy csillagjelölt. |
| 7 | Középpont + fényesség | `Imgproc.moments(maszkolt_tophat)` → `(m10/m00, m01/m00)`, fényesség = `m00` | Intenzitással súlyozott, szubpixeles középpont és integrált fényesség (fluxus). |
| 7b | Csillag-alak szűrés | szélesség/magasság ≤ 2, kitöltés ≥ 45%, oldal ≤ 15 px, a középpont fényessége ≥ a csúcs 60%-a | A csillag kicsi, kerek, tömör folt, középen a legfényesebb. A rajzolt gyűrűk (üresek), vonalak (hosszúak) és betűk (a középpontjuk két vonás közé esik) kiesnek. |
| 8 | Szűrés és rendezés | terület-szűrés + rendezés fényesség szerint, **top-N (pl. 30)** megtartása | A túl nagy foltok (Hold, lámpa, felhő) kiesnek; csak a legfényesebb csillagok maradnak. |

**Kimenet:** `List<Star(x: Float, y: Float, brightness: Float, radius: Float)>`

Ezen felül a lépés egy **normalizált bemeneti képet** is előállít a modellnek ([`StarMapRenderer.kt`](app/src/main/java/hu/constellation/finder/vision/StarMapRenderer.kt)): a kép középső négyzetéből egy fekete hátterű, 224×224-es képet, amelyre a 25 legfényesebb csillag fehér korongként kerül (sugár = `1 + 3·√(relatív fényesség)`). Ez a „tisztított csillagtérkép” sokkal egységesebb bemenet, mint a nyers kamerakép, így kevés tanítóképpel is jól általánosít a modell.

> 🔒 A renderelőnek a Kotlin- és a Python-oldalon **bájtra pontosan** egyeznie kell, különben a modell mást látna a telefonon, mint tanításkor. Ezt egy közös „golden” teszt ellenőrzi: a Python-teszt generál egy fixture-t (SHA-256 hash-ekkel), a Kotlin-teszt ugyanazt az eredményt várja el.

### 2️⃣ Mesterséges intelligencia – csillagkép osztályozása

Egy előre betanított, **TensorFlow Lite** formátumú képosztályozó modell eldönti, melyik csillagkép látható a képen.

- **Bemenet:** 224×224×3 (vagy 1 csatornás) normalizált csillagtérkép (lásd 1. lépés).
- **Kimenet:** softmax valószínűségek az osztályokra: `Orion`, `Göncölszekér`, `Kassziopeia`, `Nyilas` (+ opcionálisan egy `Egyéb / nincs csillagkép` osztály).
- **Döntés:** ha a legnagyobb valószínűség egy küszöb (pl. 0,6) alatt van, az alkalmazás nem rajzol semmit, hanem kiírja: *„Nem ismerhető fel csillagkép”*.
- **Stabilizálás:** az utolsó ~5 képkocka predikcióinak mozgóátlaga alapján dönt, így a felirat nem „villog”.

A modell kiválasztását és indoklását lásd [lent](#-a-választott-mi-modell-és-indoklása).

### 3️⃣ Vizualizáció – a csillagkép kirajzolása

A felismert csillagképhez az alkalmazás egy **sablont** tölt be (`assets/constellations.json`), amely a csillagkép fő csillagainak **nevét, relatív pozícióját, fényrendjét** és az összekötő **vonalak listáját** tartalmazza. A sablonokat nem kézzel rajzoltuk: a [`catalog.py`](training/constellation_ml/catalog.py) valódi égi koordinátáiból (RA/Dec) **gnomonikus vetítéssel** generálja az `export_tflite.py` – így a tanítóadat és a rajzolás ugyanabból a forrásból származik:

```json
{
  "key": "cassiopeia", "nameHu": "Kassziopeia", "nameLatin": "Cassiopeia",
  "stars": [{ "name": "Caph", "x": 0.0, "y": 0.23, "mag": 2.27 }, "..."],
  "lines": [[0, 1], [1, 2], [2, 3], [3, 4]]
}
```

**Illesztés** ([`TemplateMatcher.kt`](app/src/main/java/hu/constellation/finder/draw/TemplateMatcher.kt)) – egy kicsi, kimerítő RANSAC:
1. A sablon 3 legfényesebb csillagából képzett minden rendezett párt ráillesztjük a 12 legfényesebb detektált csillag minden rendezett párjára → ez egy **hasonlósági transzformációt** (eltolás + forgatás + skálázás) határoz meg. Tükrözés nem lehetséges, így egy tükrözött alakzat nem illeszkedik.
2. Minden hipotézisnél megszámoljuk, hány sablon-csillag esik egy detektált csillag közelébe (tűrés: az alakzat méretének 3%-a), **egy detektált csillagot csak egy sablon-csillaghoz rendelve**.
3. A legtöbb egyezést (döntetlennél a legkisebb hibát) adó hipotézis a jelölt, ha legalább a csillagok 60%-a megvan.
4. **Véletlen-ellenőrzés („a contrario”, NFA):** a két horgonycsillag mindig egyezik, így csak a többi számít bizonyítéknak. A csillagsűrűségből kiszámoljuk, mekkora eséllyel (`p`) esne egy pont véletlenül egy csillag közelébe, és csak akkor fogadjuk el az illesztést, ha
   `NFA = hipotézisek száma × P[Binom(n−2, p) ≥ egyezések − 2] ≤ 0,05`,
   azaz ha a véletlen várhatóan legfeljebb 0,05-ször hozna ilyen jó illesztést.
5. Az illesztett pontokat a detektált csillagra „pattintjuk”, a hiányzókat a transzformáció alapján becsüljük.

> 🧪 **Tanulság:** a véletlen-ellenőrzés előtt az illesztő 30 véletlen pontból álló mezők **94,5%-ában** „talált” csillagképet (a Kassziopeiánál a 2 horgony mellé 1 véletlen egyezés is elég volt). Utána ez **2% alatti**, miközben a teljes csillagképeket ≥ 95%-ban megtalálja.

**Rajzolás:** egy átlátszó, a `PreviewView` fölé helyezett egyedi `View` (`OverlayView`) `Canvas`-ra rajzolja:
- 🔵 a csillagokat kiemelő köröket,
- ➖ a csillagkép vonalait (félig átlátszó, lekerekített végű vonalak),
- 🏷️ a csillagkép nevét és a bizonyossági százalékot,
- 🖌️ opcionálisan a csillagkép stilizált grafikáját (pl. Orion vadász-sziluettje) a transzformációval együtt elforgatva/skálázva.

A kamerakép és a képernyő koordinátarendszere eltérhet (felbontás, elforgatás, `FILL_CENTER` vágás), ezért a koordinátákat egy közös **mátrixtranszformációval** képezzük le az overlay koordinátáira.

---

## 🧠 A választott MI-modell és indoklása

### ✅ Választás: saját, könnyűsúlyú CNN (TensorFlow Lite, int8 kvantálva)

A két felmerült opció összehasonlítása:

| Szempont | 🟢 Saját könnyűsúlyú CNN | 🔴 VGG16 transzfertanulással |
|---|---|---|
| Paraméterszám | ~0,1–0,5 millió | ~138 millió (konvolúciós rész: ~14,7 M) |
| Modellméret (TFLite) | **~0,2–1 MB** (int8) | ~60 MB (csak a konv. rész, float16) – 500+ MB teljesen |
| Futásidő mobilon | **~5–20 ms / kép** | ~200–800 ms / kép (élő képhez túl lassú) |
| Akkumulátor / melegedés | elhanyagolható | jelentős, folyamatos futásnál |
| Illeszkedés a bemenethez | jó: a bemenet egyszerű, fekete-fehér pontminta | gyenge: az ImageNet-jellemzők (textúra, tárgyrészek) itt alig hasznosak |
| Túltanulás kevés adaton | szabályozható (kicsi kapacitás + augmentáció) | befagyasztott rétegekkel kezelhető, de nagy fej kell |
| Tanítási idő | percek, akár CPU-n / Colab-on | hosszabb, GPU ajánlott |

**Indoklás röviden:**

1. **A feladat vizuálisan egyszerű.** Az 1. lépés után a modell már nem nyers fotót lát, hanem egy *fekete háttéren lévő fehér pontokból álló mintát*. Ennek felismeréséhez a pontok **térbeli elrendezését** kell megtanulni, nem összetett textúrákat – erre néhány konvolúciós réteg bőven elég. A VGG16 ImageNet-en tanult jellemzői (szőr, kerék, arc) itt nem adnak érdemi előnyt.
2. **Mobil, élő kép.** A VGG16 túl nagy és túl lassú ahhoz, hogy másodpercenként többször fusson egy átlagos telefonon. A kis CNN int8 kvantálva <1 MB, és valós időben fut.
3. **Kevés adat.** Pár tucat kép / osztály mellett egy kis kapacitású modell kevésbé hajlamos a túltanulásra, főleg erős adatbővítéssel és szintetikus adatokkal.
4. **Oktatási érték.** A hallgatók a teljes architektúrát maguk tervezik és értik meg.

**A megvalósított architektúra** (Keras, [`training/constellation_ml/model.py`](training/constellation_ml/model.py), ~191 ezer paraméter):

```text
Input(224, 224, 1)  →  Rescaling(1/255)
→ MaxPool(2×2)                                      # 224 → 112, egyetlen csillagpont sem vész el
→ [Conv2D(16, 3×3) → BatchNorm → ReLU → MaxPool]    # 112 → 56
→ [Conv2D(32, 3×3) → BatchNorm → ReLU → MaxPool]    #  56 → 28
→ [Conv2D(64, 3×3) → BatchNorm → ReLU → MaxPool]    #  28 → 14
→ [Conv2D(96, 3×3) → BatchNorm → ReLU → MaxPool]    #  14 → 7
→ [Conv2D(128, 3×3) → BatchNorm → ReLU → MaxPool]   #   7 → 3
→ GlobalAveragePooling2D → Dropout(0.3) → Dense(5, Softmax)
```

> 🧪 **Tanulság a fejlesztésből:** az első, 4 rétegű változat validációs pontossága a véletlen szintjén (~24%) ragadt. Két ok volt: (1) a receptív mező (~30 px) jóval kisebb volt egy teljes csillagképnél (80–190 px), így a háló nem „látta” egyszerre az alakzatot; (2) a ritka (szinte teljesen fekete) bemeneten a BatchNorm mozgóátlagai túl lassan követték a tanítást. A bemeneti MaxPool + 5. konvolúciós blokk és a `momentum=0.9` beállítás megoldotta mindkettőt.

> 🔁 **Kompromisszumos alternatíva:** ha a saját CNN pontossága nem elég (pl. valódi, zajos fotókon), a következő lépés **nem a VGG16**, hanem egy mobilra tervezett előtanított háló, pl. **MobileNetV3-Small** vagy **EfficientNet-Lite0** transzfertanulással (~2–5 MB). A VGG16 legfeljebb a **jelentésben, összehasonlító baseline-ként** szerepel (asztali gépen futtatva), hogy megmutassuk, a kis modell közel azonos pontosságot ér el töredék méretben.

### 📦 Mobilra optimalizálás (TensorFlow Lite)

```python
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]          # súlykvantálás
converter.representative_dataset = representative_data_gen    # teljes int8 kvantáláshoz
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.uint8
converter.inference_output_type = tf.uint8
open("constellation_classifier.tflite", "wb").write(converter.convert())
```

- **Int8 kvantálás:** ~4× kisebb modell, gyorsabb CPU-futás, minimális pontosságvesztés.
- **Delegate-ek:** Androidon kipróbálható a `GPU delegate` vagy `NNAPI`, de egy ilyen kis modellnél a CPU (XNNPACK) általában a leggyorsabb.
- **Metaadatok:** a címkék (`labels.txt`) a modell mellé, az `assets/` mappába kerülnek.

---

## 🛠️ Technológiai stack

| Réteg | Technológia | Szerep |
|---|---|---|
| 📱 Nyelv | **Kotlin** | Android alkalmazás logika |
| 🎨 UI | Android View + XML layout, Material 3, ViewBinding | Felhasználói felület, overlay |
| 📷 Kamera | **CameraX** (`Preview`, `ImageAnalysis`) | Élő kép, képkockák elemzése |
| 👁️ Képfeldolgozás | **OpenCV 4.x Android SDK** | Szűrés, thresholding, kontúrok, transzformáció-becslés |
| 🧠 Inferencia | **TensorFlow Lite / LiteRT** (`com.google.ai.edge.litert`, int8 modell) | On-device osztályozás |
| ⚙️ Párhuzamosság | Kotlin Coroutines | Háttérszálas elemzés, UI frissítés |
| 🐍 Tanítás | **Python 3.10+, TensorFlow / Keras**, NumPy, OpenCV-Python, Matplotlib | Adatelőkészítés, szintetikus generálás, tanítás, konverzió |
| ☁️ Tanítási környezet | Google Colab / Kaggle Notebooks / helyi gép | GPU nem kötelező |
| 🔁 Alternatíva | PyTorch + **PyTorch Mobile / ExecuTorch** | Ha a csapat PyTorch-ot preferál |
| 🧪 Tesztelés | JUnit 4 (JVM), pytest | Pipeline-lépések egységtesztjei + Kotlin↔Python golden teszt |

---

## 📚 Adathalmazok és betanítás

### Felhasználható Kaggle adathalmazok

| Adathalmaz | Tartalom | Felhasználás a projektben |
|---|---|---|
| 🔗 [Constellation Names](https://www.kaggle.com/datasets/diaaessam/constellation-names) | Csillagképek nevei és alapadatai | Címkék, latin/magyar nevek, metaadatok a felülethez |
| 🔗 [StarConstellation2](https://www.kaggle.com/datasets/tejask257/starconstellation2) | Csillagképekről készült, osztályozott képek | **Elsődleges tanító-/tesztadat** a CNN-hez |
| 🔗 [Types of Constellations](https://www.kaggle.com/datasets/riyajadhav04/types-of-constellations) | Különböző csillagképek képei osztályonként | Kiegészítő tanítóadat, validációs halmaz |
| 🔗 [SDSS Stars and Galaxies Classification](https://www.kaggle.com/datasets/nikitamanaenkov/sdss-stars-and-galaxies-classification/data) *(opcionális)* | SDSS égboltfelvételek csillag/galaxis címkékkel | *Kiegészítő:* ha a detektálásnál a csillagokat el kell választani a galaxisoktól / diffúz objektumoktól |

> ⚠️ A Kaggle adathalmazok licencét használat előtt ellenőrizni kell, és a forrást a dokumentációban fel kell tüntetni.

### 🧪 Szintetikus adatgenerálás

Mivel osztályonként csak pár tucat valódi kép áll rendelkezésre, a tanítóhalmaz nagy része **szintetikusan generálható** – ez a projekt egyik legfontosabb trükkje:

1. A csillagképek valódi csillagainak égi koordinátáit (rektaszcenzió, deklináció) és fényességét (magnitúdó) egy nyílt katalógusból (pl. *Yale Bright Star Catalogue* / *HYG Database*) vesszük.
2. Ezeket síkra vetítjük, és fekete háttérre fehér pontként rajzoljuk (pontméret ∝ fényesség).
3. Véletlenszerűen hozzáadunk **háttércsillagokat**, zajt és a következő augmentációkat.

Így osztályonként akár **több ezer** változatos kép készíthető percek alatt, és a bemenet pontosan olyan formátumú, mint amit az 1. lépés a valódi kameraképből előállít.

### 🔄 Adatbővítés (data augmentation)

| Augmentáció | Indok |
|---|---|
| Forgatás (0–360°) | A csillagkép az égen és a telefonban bármilyen szögben állhat. |
| Skálázás (0,6–1,4×) | Különböző látószög / zoom. |
| Eltolás | A csillagkép nem mindig a kép közepén van. |
| Tükrözés ❌ **nem** | A tükrözött csillagkép már egy *másik* alakzat – ez hamis tanítóadat lenne! |
| Csillagok elhagyása (dropout, 0–20%) | Felhő, fényszennyezés, halvány csillagok hiánya. |
| Extra háttércsillagok | A valódi égbolton sok egyéb csillag is látszik. |
| Fényesség- és pontméret-zaj | Eltérő expozíció, szenzor. |
| Gauss-zaj, enyhe elmosás | Kamera zaja, bemozdulás. |
| Kis perspektivikus torzítás | A telefon nem pontosan merőlegesen néz az égre. |

Keras-ban pl. `tf.keras.layers.RandomRotation`, `RandomZoom`, `RandomTranslation`, `GaussianNoise` rétegekkel, vagy az **Albumentations** könyvtárral.

### 🏋️ Tanítási folyamat

1. **Előfeldolgozás:** a Kaggle-képeket ugyanazzal az OpenCV-pipeline-nal (1. lépés) alakítjuk csillagtérképpé, mint amit az app használ – **így a tanítási és a futási bemenet azonos eloszlású**.
2. **Felosztás:** 70% tanító / 15% validációs / 15% teszt – a teszthalmazban **csak valódi** (nem szintetikus) képek legyenek!
3. **Tanítás:** Adam optimalizáló, `lr = 1e-3`, `categorical_crossentropy`, 30–50 epoch, `EarlyStopping` + `ReduceLROnPlateau`.
4. **Kiértékelés:** pontosság, osztályonkénti precision/recall, **konfúziós mátrix**; összehasonlítás a VGG16 baseline-nal.
5. **Konverzió:** TFLite + int8 kvantálás, majd a kvantált modell pontosságának újramérése.
6. **Beépítés:** a `.tflite` és `labels.txt` fájlok másolása az `app/src/main/assets/` mappába.

---

## 📈 Eredmények (aktuális modell)

Tanítás: 12 500 szintetikus csillagtérkép (2 500 / osztály), 25 epoch (early stopping), CPU-n, Apple M-sorozaton.

| Mérés | Pontosság |
|---|---|
| Szintetikus teszthalmaz (Keras, float32) | **77,9%** |
| Ugyanez int8 TFLite modellel (201 KiB) | **77,6%** |
| Teljes lánc: szintetikus éjszakai **fotó** → OpenCV detektor → renderer → TFLite | **90,0%** |

Konfúziós mátrix a teljes láncra (sor = valódi, oszlop = jósolt):

| | Orion | Göncölszekér | Kassziopeia | Nyilas | Egyéb |
|---|---|---|---|---|---|
| **Orion** | 60 | 0 | 0 | 0 | 0 |
| **Göncölszekér** | 0 | 59 | 0 | 0 | 1 |
| **Kassziopeia** | 0 | 2 | 57 | 1 | 0 |
| **Nyilas** | 0 | 0 | 2 | 58 | 0 |
| **Egyéb (nincs csillagkép)** | 3 | 5 | 9 | 7 | 36 |

**Értelmezés:**
- A szintetikus tesztkészlet szándékosan nehéz (akár 25 háttércsillag, 20% hiányzó csillag, torzítás), ezért alacsonyabb rajta a pontosság, mint a realisztikusabb fotókon.
- A gyenge pont az **„Egyéb” osztály** (60% felidézés): véletlen csillagmezőkben a modell hajlamos alakzatot „látni”. Ezt a gyakorlatban a **3. lépés geometriai ellenőrzése** szűri: rajzolás csak akkor történik, ha a bizonyosság ≥ 60%, a sablon ráilleszthető a csillagok legalább 60%-ára, **és** az illesztés átmegy a véletlen-ellenőrzésen (lásd 3. lépés).
- A tanítási pontosság (91%) és a validációs (77%) közti különbség enyhe túltanulást jelez – több/változatosabb (valódi Kaggle) adat és erősebb regularizáció javíthat rajta.
- ⚠️ Valódi égbolt-fotókon a modellt még nem mértük; ehhez a Kaggle adathalmazokat a `preprocess.py`-val kell feldolgozni.

---

## 📁 Projektstruktúra

```text
StarConstellation/
├── app/                                        # Android alkalmazás (Kotlin)
│   └── src/
│       ├── main/
│       │   ├── java/hu/constellation/finder/
│       │   │   ├── MainActivity.kt             # UI: élő/fotó mód, csúszka, éjszakai mód, mentés
│       │   │   ├── camera/FrameAnalyzer.kt     # CameraX képkocka → álló, szürke OpenCV Mat
│       │   │   ├── vision/StarDetector.kt      # 1. lépés – OpenCV csillagdetektálás
│       │   │   ├── vision/StarMapRenderer.kt   # 1→2. lépés – 224×224-es csillagtérkép
│       │   │   ├── ml/ConstellationClassifier.kt  # 2. lépés – TFLite inferencia
│       │   │   ├── ml/PredictionSmoother.kt    # mozgóátlag az utolsó 5 képkockára
│       │   │   ├── draw/TemplateMatcher.kt     # 3. lépés – sablon illesztése a csillagokra
│       │   │   ├── draw/OverlayView.kt         # 3. lépés – rajzolás a kép fölé
│       │   │   └── pipeline/ConstellationPipeline.kt  # a 3 lépés összekötése
│       │   ├── assets/                         # export_tflite.py generálja
│       │   │   ├── constellation_classifier.tflite
│       │   │   ├── labels.txt
│       │   │   └── constellations.json         # csillagkép-sablonok (pontok + vonalak)
│       │   └── res/                            # layout, magyar szövegek, téma, ikonok
│       └── test/                               # JVM egységtesztek (renderer, illesztés, predikció)
├── docs/Csillagkep_bemutato.pptx              # Projektbemutató (PowerPoint)
├── training/                                   # Modell tanítása (Python)
│   ├── constellation_ml/
│   │   ├── catalog.py                          # csillagképek valódi RA/Dec adatai + vetítés
│   │   ├── detect.py                           # az app StarDetector-ának Python-ikertestvére
│   │   ├── render.py                           # az app StarMapRenderer-ének ikertestvére
│   │   ├── synth.py                            # szintetikus csillaglisták és éjszakai fotók
│   │   ├── dataset.py, model.py
│   ├── generate_synthetic.py                   # tanító/validációs/teszt halmazok
│   ├── preprocess.py                           # Kaggle-fotók → csillagtérképek (opcionális)
│   ├── train.py                                # tanítás + konfúziós mátrix
│   ├── export_tflite.py                        # int8 TFLite + labels + sablonok → app/assets
│   ├── evaluate_e2e.py                         # teljes lánc mérése szintetikus fotókon
│   ├── tests/                                  # pytest
│   └── requirements.txt
└── README.md
```

---

## 🚀 Telepítés és futtatás

### Előfeltételek

- **Android Studio** (Ladybug vagy újabb), Android SDK 35
- **JDK 17**
- Android telefon **Android 8.0 (API 26)** vagy újabb verzióval, kamerával (emulátoron csak a fotó mód tesztelhető érdemben)
- *(Tanításhoz)* **Python 3.10+**, opcionálisan Kaggle-fiók és API-kulcs

### 1. A repó klónozása

```bash
git clone https://github.com/<felhasznalo>/StarConstellation.git
cd StarConstellation
```

### 2. *(Opcionális)* A modell újratanítása

A repó tartalmazza a betanított modellt (`app/src/main/assets/`), így ez a lépés kihagyható.

```bash
cd training
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest                                    # Python-tesztek (a Kotlin golden fixture-t is frissíti)
python generate_synthetic.py --per-class 2500       # ~12 500 szintetikus csillagtérkép
python train.py --epochs 40                         # CPU-n is működik (Apple M-sorozaton ~20–30 perc)
python export_tflite.py                             # → ../app/src/main/assets/
python evaluate_e2e.py                              # teljes lánc: fotó → detektor → modell
```

**Valódi fotók hozzáadása (Kaggle):** a [Kaggle API-kulcs](https://www.kaggle.com/docs/api) beállítása után:

```bash
pip install kaggle
kaggle datasets download -d tejask257/starconstellation2 -p data/kaggle/ --unzip
kaggle datasets download -d riyajadhav04/types-of-constellations -p data/kaggle/ --unzip
python preprocess.py --src data/kaggle --out data/real.npz   # osztálymappák neve alapján
python train.py --epochs 40                                  # a real.npz-t automatikusan felhasználja
```

A `preprocess.py` a mappanevekből ismeri fel az osztályt (pl. `orion`, `ursa major` / `big dipper`, `cassiopeia`, `sagittarius`); a többi mappát kihagyja. A valódi képek 30%-a külön, csak valódi képekből álló teszthalmazba kerül.

### 3. Függőségek

Minden függőség Gradle-lel, a Maven Centralról / Google Mavenről érkezik (`gradle/libs.versions.toml`) – az OpenCV-t sem kell külön letölteni:

```kotlin
implementation("org.opencv:opencv:4.12.0")
implementation("com.google.ai.edge.litert:litert:1.4.0")   // a TensorFlow Lite utódja, ugyanazzal az API-val
implementation("androidx.camera:camera-camera2:1.4.1")   // + camera-lifecycle, camera-view
```

Az OpenCV inicializálása az alkalmazás indulásakor: `OpenCVLoader.initLocal()`.

> 📐 **16 KB-os memórialapok:** az Android 15+ eszközök egy része 16 KB-os lapmérettel fut. Az OpenCV 4.10 és a TFLite 2.16 natív könyvtárai erre nincsenek felkészítve (az app „kompatibilitási módban” fut, figyelmeztetéssel). Ezért használjuk az **OpenCV 4.12**-t és a **LiteRT**-t – ezek már 16 KB-ra igazítottak.

Parancssorból:

```bash
./gradlew :app:testDebugUnitTest     # Kotlin egységtesztek
./gradlew :app:assembleDebug         # APK: app/build/outputs/apk/debug/app-debug.apk
```

### 4. Futtatás emulátoron (parancssorból)

```bash
~/Library/Android/sdk/emulator/emulator -avd Pixel_7 &
~/Library/Android/sdk/platform-tools/adb install -r -g app/build/outputs/apk/debug/app-debug.apk
~/Library/Android/sdk/platform-tools/adb shell am start -n hu.constellation.finder/.MainActivity
```

Az emulátor „kamerája” egy virtuális 3D szoba – ezen az app helyesen jelzi, hogy nem éjszakai égbolt. A felismerés teszteléséhez tölts fel egy égboltfotót (pl. `adb push kep.png /sdcard/Pictures/`), és használd a **Fotó** módot.

### 5. Futtatás Android Studióban

1. *File → Open…* → a `StarConstellation` mappa megnyitása.
2. Várd meg a **Gradle Sync** befejezését.
3. A telefonon kapcsold be a **Fejlesztői beállítások → USB-hibakeresés** opciót, majd csatlakoztasd USB-n (vagy használd a *Wireless debugging*-ot).
4. Válaszd ki az eszközt, és nyomd meg a ▶️ **Run 'app'** gombot.
5. Első indításkor engedélyezd a **kamerahozzáférést**.
6. Irányítsd a telefont egy tiszta, sötét égboltra – vagy teszteléshez egy monitoron megjelenített csillagtérképre 🖥️⭐.

---

## ⚠️ Korlátok és ismert problémák

- 🌗 **Éjszakai égbolt ellenőrzése:** ha a kép átlagos fényessége 70 (0–255 skálán) fölött van, az app nem keres csillagokat („A kép túl világos”). E nélkül egy világos szobában (pl. egy tévén lévő sakktábla-mintán) is „Oriont” látott – ezt az emulátoros teszt derítette ki.
- 🎨 **Rajzolt képek:** a csillag-alak szűrés és a véletlen-ellenőrzés óta az app saját elmentett pillanatképe (rajzolt körök, vonalak, feliratok) már nem ad téves csillagképet – az emulátoron 30 helyett 5 „csillag” marad, és nincs illesztés. Az „i” betűk pontjai viszont valóban csillag alakúak, ezeket a detektor nem tudja kiszűrni.
- ✳️ **Kassziopeia hiányos csillaggal:** az 5 csillagos „W” csak akkor rajzolódik ki, ha mind az 5 csillag látszik. 4 pont egy 15 csillagos mezőben statisztikailag nem különböztethető meg a véletlentől, ezért az illesztő ilyenkor (helyesen) elutasít. A nagyobb csillagképek (Orion, Göncölszekér, Nyilas) egy hiányzó csillaggal is ≥ 85%-ban felismerhetők.
- 🔤 **Apró szöveg:** ~10 px-es, vékony betűk elmosva valóban kis kerek foltok; ezeket csak az illesztő véletlen-ellenőrzése szűri.
- 📉 A telefonkamerák éjszaka zajosak, és rövid expozícióval csak a legfényesebb csillagokat látják – városi fényszennyezés mellett előfordulhat, hogy egy csillagképből csak 2–3 csillag detektálható.
- 🌫️ Felhők, a Hold, repülők és utcai lámpák hamis „csillagokat” adhatnak (ezeket a méret-szűrés részben kiszűri).
- 🔄 A modell 4 (+1) osztályra van tanítva; ismeretlen csillagkép esetén a bizonyossági küszöb véd a téves rajzolás ellen, de nem tökéletesen.
- 📐 A sablonillesztés síkbeli közelítés; nagy látószögnél a vetítési torzítás miatt a vonalak kissé elcsúszhatnak.

---

## 🔭 Jövőbeli fejlesztési lehetőségek

- 🧭 **Giroszkóp, gyorsulásmérő és iránytű integráció** – a telefon tájolásából és a GPS-helyzetből + időből kiszámítható, hogy merre néz a kamera; így előre tudható, mely csillagképek lehetnek a képen (csökken a keresési tér, nő a pontosság).
- 🌍 **Több csillagkép támogatása** – fokozatosan mind a 88 hivatalos IAU-csillagkép.
- 📐 **Geometriai „plate solving”** – a csillagháromszögek / -négyszögek hash-alapú illesztése (mint az *Astrometry.net*-nél) a CNN kiegészítésére vagy kiváltására, osztályozás helyett pontos égi pozíció meghatározással.
- 🎯 **Objektumdetektálás osztályozás helyett** – pl. YOLO-alapú modell, amely egy képen több csillagképet is megtalál és bekeretez.
- 🪐 **Bolygók, Hold és fényes mélyég-objektumok** jelölése (pl. Orion-köd, Androméda-galaxis) – itt hasznos lehet az SDSS adathalmaz.
- 🗣️ **Ismeretterjesztő tartalom** – a csillagkép mitológiája, legfényesebb csillagai, megfigyelési tippek; magyar és angol nyelven.
- ☁️ **Fényszennyezés- és felhőzet-előrejelzés** API integrálása („ma este jó-e az ég?”).
- 🧩 **Jetpack Compose** alapú, modernebb UI és ARCore-os térbeli rögzítés.
- 📈 **Folyamatos tanulás** – a felhasználók által megerősített (anonim) képekből bővülő adathalmaz.

---

## 👥 Csapat

| Név |
|---|
| Herman István János |
| Izsó Krisztina |
| Kövesdi Attila |

📊 A projekt bemutatója (12 dia, magyarul, előadói jegyzetekkel): [`docs/Csillagkep_bemutato.pptx`](docs/Csillagkep_bemutato.pptx)

---

## 📎 Hivatkozások

- [OpenCV dokumentáció – Thresholding](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html)
- [TensorFlow Lite – Post-training quantization](https://www.tensorflow.org/lite/performance/post_training_quantization)
- [Android CameraX – Image analysis](https://developer.android.com/media/camera/camerax/analyze)
- [HYG csillagadatbázis](https://github.com/astronexus/HYG-Database)
- Simonyan, K., Zisserman, A. (2014): *Very Deep Convolutional Networks for Large-Scale Image Recognition* (VGG16)
- Howard, A. et al. (2019): *Searching for MobileNetV3*

---

<p align="center">
  Készült ❤️-vel és ☕-val egy egyetemi projekt keretében · 2026<br>
  <i>„Nézz fel a csillagokra, ne a lábad elé.” – Stephen Hawking</i>
</p>
