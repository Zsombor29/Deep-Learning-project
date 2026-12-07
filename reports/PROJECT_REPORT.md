# Szakmai projektbeszámoló
## Mélytanulás alapú előrejelzés gazdasági gráfok MOHO körmentesítési eredményeire

## 1. Összefoglaló

A projekt azt vizsgálja, hogy a generált, irányított gazdasági gráfok előzetesen ismert, aggregált tulajdonságaiból mennyire becsülhetők meg a MOHO kördetektáló és körmentesítő algoritmus eredményei. A kísérlet három gráfgeneráló családra épül: Erdős–Rényi-szerű véletlen gráfokra (ER), preferenciális kapcsolódású Barabási–Albert gráfokra (BA), illetve módosított, erősebben centralizált Barabási–Albert gráfokra (MBA).

A rendelkezésre bocsátott 12.csv, 13.csv és 14.csv fájlokból **4 014 érvényes mérési rekord** került feldolgozásra. A projekt egy klasszikus gépi tanulási baseline-t (Random Forest) és két eltérő neurális hálózati architektúrát (CompactMLP, DeepMLP) hasonlít össze négy regressziós célváltozóra.

A fő eredmény: a Random Forest a véletlen, ismert feltételeken belüli tesztelésben rendkívül pontos, míg az egész generálási feltételcsoportokat visszatartó, szigorúbb vizsgálatban a CompactMLP három célváltozónál is versenyképes vagy jobb. Ez azt mutatja, hogy a gráfgenerálási paraméterek és a kezdeti aggregált értékek jelentős információt hordoznak a MOHO kimenetéről.

**Korlátozás:** a CSV-k nem tartalmazzák a gráfok tényleges él-listáját. Ezért a megvalósított projekt táblázatos MLP-alapú előrejelzés, nem GNN és nem egyedi gráftopológia-alapú predikció. A GNN továbbfejlesztéshez szükséges adatstruktúra külön dokumentálva van.

## 2. Probléma, bemenet és kimenet

### Bemenet

A modell kizárólag a MOHO futtatása előtt rendelkezésre álló adatokat használja:

- gráfcsalád (ER, BA, MBA);
- csúcsok száma (`Vertices`);
- kezdeti élek száma (`Edges`);
- gráfgenerálási paraméter (`M parameter`);
- az irányított gráf újraszámolt sűrűsége;
- kezdeti teljes élérték (`FullAmount`);
- átlagos kezdeti élérték (`FullAmount / Edges`).

### Kimenetek

Négy külön regressziós feladat készült:

1. `CyclesFound` – a MOHO által talált körök száma;
2. `RemovedEdges` – a körmentesítés során eltávolított élek száma;
3. `ReducedValue` – a redukált összérték;
4. `Reduction_Percent` – a redukció százalékos mértéke.

A futási időt nem használtam bemeneti változóként, mivel az algoritmus kimenete, és jelentősen függhet a hardvertől, a fordítótól és a futtatási környezettől.

## 3. Dataset és adatforrás

A generátorok és az adathalmazok közötti megfeleltetést a mellékelt `tesztbázis kódok.xlsx` munkafüzet adja meg.

| Forrás | Gráfcsalád | Generátorazonosító | CSV-rekord |
|---|---|---|---:|
| 12.csv | ER | GEN_ER_03 | 1 063 |
| 13.csv | BA | GEN_BA_02 | 1 535 |
| 14.csv | MBA | GEN_MBA_02 | 1 416 |
| **Összesen** | | | **4 014** |

A munkafüzet 12-es adathalmazhoz 1 062, a 14-eshez 1 415 iterációt jegyez, miközben a feltöltött CSV-k 1 063, illetve 1 416 adatsort tartalmaznak. A két plusz sort nem töröltem automatikusan: a CSV-azonosítók mindkét esetben folyamatosak, de a nyilvántartási eltérést dokumentálni kell.

### Paraméterlefedettség

| Gráfcsalád | Minták | Csúcsszám-tartomány | M-tartomány | Feltételkombinációk |
|---|---:|---:|---:|---:|
| ER | 1 063 | 1 000–6 000 | 1–10 (10-es érték is) | 36 |
| BA | 1 535 | 1 000–10 000 | 1–10 (10-es érték is) | 52 |
| MBA | 1 416 | 1 000–8 000 | 1–10 | 48 |
| **Összesen** | **4 014** | | | **136** |

A legtöbb `(Model, Vertices, M)` feltételhez 30 ismétlés tartozik. A legkisebb csoportokban ER esetén 13, BA esetén 5, MBA esetén 6 minta található.

### Célváltozók leíró adatai

| Gráfcsalád | Átlagos körszám | Medián körszám | Átlagos redukció | Medián redukció | Kör nélküli minták |
|---|---:|---:|---:|---:|---:|
| ER | 3 946,50 | 2 300 | 37,36% | 44,50% | 26 (2,45%) |
| BA | 6 513,37 | 3 532 | 40,93% | 48,35% | 180 (11,73%) |
| MBA | 7 056,97 | 5 025,5 | 53,55% | 57,20% | 0 (0%) |

Ezek a statisztikák a szintetikus generátorok és a MOHO algoritmus jelenlegi paraméterezésének eredményei; önmagukban nem jelentenek közvetlen empirikus állítást valós vállalati hálózatokról.

## 4. Adattisztítás és adatminőség

A feldolgozás ellenőrizte a kötelező oszlopokat, a numerikus átalakításokat, a hiányzó értékeket és a gráfértékek logikai konzisztenciáját.

Ellenőrzött feltételek:

- `Vertices > 1`;
- `0 ≤ Edges ≤ Vertices × (Vertices − 1)`;
- `FullAmount > 0`;
- `0 ≤ ReducedValue ≤ FullAmount`;
- `0 ≤ RemovedEdges ≤ Edges`;
- `CyclesFound ≥ 0`;
- `ExecutionTime_ms ≥ 0`.

A 4 014 rekordban a kötelező mezők hiányzó értékeinek száma nulla, a logikai ellenőrzéseken egyetlen érvénytelen rekord sem maradt. A meglévő `Reduction_Percent` és `RemovedEdges_Percent` oszlopok visszaszámolhatók a számlálókból: a maximális abszolút eltérés körülbelül `5 × 10⁻⁹`, ami lebegőpontos kerekítési különbség.

### Sűrűségkorrekció

A gráfgenerátorok irányított gráfként vannak dokumentálva. Egyszerű, hurok nélküli irányított gráfnál a lehetséges rendezett élek száma `V(V−1)`, ezért az alkalmazott sűrűség:

\[
D_{dir}=\frac{E}{V(V-1)}\times100\%.
\]

A forrás-CSV `Density` mezője az ER és BA adatoknál jellemzően a `2E/[V(V−1)]` képletnek felel meg, vagyis az irányított hálózatra az undirected-equivalent értéket adja. Az MBA adathalmazban ezen felül legalább egy kiugró, a képlettel nem egyező forrásérték található (az első rekordnál 5,0). Emiatt a modell nem használja közvetlenül az eredeti `Density` oszlopot: minden rekordnál az `Edges` és `Vertices` alapján számítja újra a helyes irányított sűrűséget. A forrásérték az audit céljára megmarad.

### Duplikátumok

Az ID-k és forrásfájl-nevek elhagyásával 11 teljesen azonos aggregált rekord-aláírás található. Ezeket nem töröltem: azonos aggregált metrikák különböző véletlenszerű gráfpéldányokból is előállhatnak, és él-lista vagy grágujjlenyomat nélkül nem bizonyítható, hogy valódi duplikált gráfokról van szó. A csoportos felosztás a teljes `(Model, Vertices, M)` feltételeket együtt tartja.

## 5. Feature engineering és adatszivárgás elkerülése

A végleges bemeneti vektor 9 változóból áll:

1. `log_vertices`;
2. `log_edges`;
3. `density_directed_pct`;
4. `m_parameter`;
5. `log_full_amount`;
6. `mean_edge_value`;
7. `model_ER`;
8. `model_BA`;
9. `model_MBA`.

A következők kifejezetten nem kerülnek inputként a MOHO-kimenet előrejelzéséhez: `CyclesFound`, `RemovedEdges`, `ReducedValue`, `Reduction_Percent`, `RemovedEdges_Percent`, `ExecutionTime_ms`, `ID`, `Sample_ID`. Ezzel elkerüljük, hogy a modell olyan változóból következtessen, amely csak az algoritmus futtatása után ismerhető meg, vagy magát a célváltozót tartalmazza.

A `FullAmount` bemeneti változóként azért szerepel, mert a projekt a forrásadat értelmezése szerint a MOHO előtti teljes élértéket reprezentálja. Ezt a definíciót a kutatás végleges módszertani leírásában a generátorkóddal is egyeztetni kell.

## 6. Train / validation / test felosztás

Két, eltérő kérdésre válaszoló protokollt alkalmaztam.

### A. Stratifikált véletlen felosztás

- train: 2 608 minta (65%);
- validation: 603 minta (15%);
- test: 803 minta (20%).

A felosztás a gráfcsalád szerint stratifikált. Ez azt méri, mennyire lehet egy új, független generálási ismétlés eredményét előre jelezni olyan feltételek mellett, amelyekből már szerepelt adat a tanításban. Ugyanazon `(Model, Vertices, M)` kombináció mintái előfordulhatnak több részhalmazban, ezért ez nem az ismeretlen paraméterkombinációkon való általánosítás tesztje.

### B. Ismeretlen feltételcsoportok visszatartása

- train: 2 569 minta, 87 feltételcsoport;
- validation: 605 minta, 21 feltételcsoport;
- test: 840 minta, 28 feltételcsoport.

Itt a csoport kulcsa `(Model, Vertices, M parameter)`. Egyetlen ilyen csoport sem szerepel egyszerre két felosztásban. Ez szigorúbb, mert a teszt olyan teljes paraméterkombinációkat tartalmaz, amelyeket a modell a tanítás és a validáció során nem látott.

Mindkét protokollban a scaler kizárólag a train részhalmazon tanul. Az architektúra-választás a validation MAE alapján történik; a testhalmaz kizárólag végső értékelésre szolgál.

## 7. Modellek és tanítás

### Baseline: Random Forest

- 120 döntési fa;
- `min_samples_leaf = 2`;
- `max_features = 0.9`;
- rögzített random seed.

A baseline azt mutatja meg, hogy a regressziós feladat mennyire oldható meg nem neurális, de nemlineáris modellel.

### CompactMLP

- 9 bemeneti változó;
- 64 neuronos ReLU réteg;
- 0,05 dropout;
- 32 neuronos ReLU réteg;
- lineáris kimeneti réteg.

### DeepMLP

- 128 → 96 → 64 → 32 rejtett dimenziók;
- LayerNorm;
- GELU aktivációk;
- 0,15 / 0,12 / 0,10 dropout;
- lineáris regressziós kimenet.

### Közös tanítási beállítások

- keretrendszer: PyTorch;
- optimizer: AdamW;
- learning rate: `0.001`;
- weight decay: `0.0001`;
- loss: MSE;
- full-batch tanítás (a több ezer soros, 9 feature-ös táblázat kis mérete miatt);
- maximális epoch: 200;
- early stopping türelem: 20 epoch;
- ReduceLROnPlateau scheduler;
- gradient clipping: 5,0;
- rögzített seed: 42.

A `CyclesFound`, `RemovedEdges` és `ReducedValue` targetek `log1p` transzformációt kapnak. A `Reduction_Percent` eredeti skálán marad. A transzformált targeteket a train részhalmaz átlaga és szórása szerint standardizálja a kód, a predikciókat pedig visszatranszformálja az eredeti mértékegységre. A kimenetekre fizikai korlátok is érvényesek: az eltávolított élek száma nem haladhatja meg a kezdeti élszámot, a redukált érték nem haladhatja meg a kezdeti teljes értéket, a százalékos redukció pedig 0–100% közé kerül.

### Learning-rate ablation

A hiperparaméter-vizsgálat részeként a CompactMLP modellt a `Reduction_Percent` célváltozóra három learning rate beállítással is lefuttattam: `0.0003`, `0.001` és `0.003`. A train/validation/test felosztás és a többi beállítás azonos maradt.

| Learning rate | Best epoch | Validation MAE | Test MAE | Test RMSE | Test R² |
|---:|---:|---:|---:|---:|---:|
| 0,0003 | 200 | 2,647 | 2,591 | 3,748 | 0,96665 |
| 0,0010 | 200 | 1,005 | 0,984 | 1,477 | 0,99482 |
| 0,0030 | 200 | **0,815** | **0,778** | **1,179** | **0,99670** |

A vizsgált tartományban a `0.003` learning rate adta a legjobb validation és test MAE-t. A 200 epochos vizsgálati keretben mindhárom beállítás elérte a maximális epochot; a tanulási görbék azonban már nagyjából az első 50 epoch után jelentősen ellaposodtak. A kiválasztott, finomhangolt modell külön `CompactMLP_tuned.joblib` artefaktumként is mentésre került, és a CLI demó ezt a változatot is megjeleníti.

## 8. Eredmények

A következő táblázatokban a validation adaton kiválasztott modell testteljesítménye szerepel. A modellkiválasztás nem használta a teszthalmazt.

### A. Ismert paraméterfeltételek melletti új minták

| Target | Kiválasztott modell | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| CyclesFound | Random Forest | 73,79 kör | 144,80 | 0,99950 |
| RemovedEdges | Random Forest | 97,69 él | 200,80 | 0,99967 |
| ReducedValue | Random Forest | 5 553,03 | 10 212,22 | 0,99977 |
| Reduction_Percent | Random Forest | 0,495 százalékpont | 0,693 | 0,99886 |

A neurális modellek is erős eredményt értek el. A random teszten a CompactMLP R² értékei a négy targetre rendre 0,9853; 0,9847; 0,9692; 0,9948. A DeepMLP a százalékos redukcióra R² = 0,9979 eredményt ért el, de a többi targetre nem múlta felül a Random Forest baseline-t.

### B. Teljes generálási feltételcsoportok visszatartása

| Target | Validation alapján kiválasztott modell | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| CyclesFound | CompactMLP | 629,13 kör | 925,79 | 0,98639 |
| RemovedEdges | CompactMLP | 1 113,62 él | 1 699,78 | 0,98320 |
| ReducedValue | Random Forest | 67 356,36 | 107 821,19 | 0,98137 |
| Reduction_Percent | CompactMLP | 1,407 százalékpont | 2,232 | 0,98920 |

A CompactMLP a visszatartott feltételcsoportok esetén a körszám, az eltávolított élek és a százalékos redukció előrejelzésében a validation alapján kiválasztott modell. A redukált összértéknél a Random Forest maradt a validation alapján választott modell.

### Tanítási és teszthiba összevetése

A train és test hibák összevetése segít az illeszkedés értelmezésében. A véletlen felosztásban a Random Forest train MAE értékei alacsonyabbak a test MAE-nél, de a teszthiba továbbra is alacsony. Az ismeretlen feltételcsoportos tesztben a Random Forest train és test MAE közötti különbség jóval nagyobb (például a körszámnál kb. 38 vs. 1 080), ami azt jelzi, hogy az új paraméterkombinációk más eloszlást képviselnek. A CompactMLP ezen a szigorúbb protokollon kisebb generalizációs rést mutatott a körszámnál (kb. 372 train MAE vs. 629 test MAE), az eltávolított éleknél (kb. 667 vs. 1 114), illetve a százalékos redukciónál (kb. 0,99 vs. 1,41 százalékpont). A DeepMLP tanítási hibája is viszonylag magas maradt, és nem javította következetesen a CompactMLP eredményeit; a mélyebb hálózat ebben a kis dimenziós, aggregált táblázatos feladatban nem bizonyult előnyösnek.

### Eredmények értelmezése

1. A véletlen felosztás melletti nagyon magas R² részben annak köszönhető, hogy ugyanazon generálási feltételek több ismétlése megjelenik a train és test adatokban. Ez a valós használatban új, de hasonló beállítású gráfpéldányokra vonatkozó becslési kérdést modellezi.
2. Az ismeretlen feltételcsoportos teszt szigorúbb és informatívabb az általánosítás szempontjából. Itt a CompactMLP három célváltozónál erős eredményt adott, ami alátámasztja, hogy a megtanult összefüggések nem kizárólag a pontosan ismert konfigurációk memorizálásából állnak.
3. A mélyebb hálózat nem automatikusan jobb. A DeepMLP nem adott általánosan javuló eredményt, ami arra utal, hogy a rendelkezésre álló mintamennyiséghez és a kilenc aggregált feature-höz a kompaktabb modell megfelelőbb lehet.
4. Az abszolút célok skálája nagyon eltérő, ezért a MAE csak a megfelelő mértékegységgel együtt értelmezhető. A `Reduction_Percent` esetén a MAE százalékpontban értendő.

## 9. Hibaelemzés

A projekt külön CSV-kben részletezi a validation alapján kiválasztott modellek hibáit:

- `error_by_graph_family.csv` – ER / BA / MBA bontás;
- `error_by_graph_size.csv` – csúcsszám szerinti bontás;
- `error_by_density_quartile.csv` – irányított sűrűség szerinti kvartilisek;
- `hard_cases_reduction_percent.csv` – a százalékos redukció legnagyobb abszolút hibái.

A teszteredményekben a hiba modellcsaládonként eltér. Ez fontos, mert az összesített MAE önmagában elfedheti a BA, ER és MBA közötti különbségeket. A további TDK-vizsgálatban célszerű külön elemezni az egyes generátorokat és a paramétertartomány széleit is.

## 10. Interpretálhatóság

Permutation importance készült a `Reduction_Percent` feladatra mind a Random Forest baseline, mind a DeepMLP esetében. A módszer egy bemeneti feature értékeit véletlenszerűen felcseréli a teszthalmazon, majd méri, mennyivel romlik a MAE.

A Random Forest modellnél az `M parameter` felcserélése okozta a legnagyobb hibanövekedést (átlagosan kb. 19,35 százalékpont MAE-növekedés a kiinduló kb. 0,495 MAE-hez képest), ezt az MBA modelljelző és az irányított sűrűség követte. A negatív vagy közel nulla fontosságú változók ebben a modellben kevés önálló prediktív többletet adtak. A korreláló feature-ök miatt a permutation importance nem tekinthető oksági magyarázatnak; a változók közötti redundancia módosíthatja az egyedi fontosságukat. A DeepMLP permutation importance elemzésében szintén az `M parameter`, az él- és csúcsszám, valamint a kezdeti teljes érték mutatott nagyobb hozzájárulást; a `mean_edge_value` önálló hozzájárulása kicsi volt.

## 11. Transfer learning és GNN lehetőség

Transfer learninget a jelenlegi projektben nem alkalmaztam. A feladat saját, kis dimenziós, táblázatos aggregált feature-ökön alapul; nincs olyan egyértelműen releváns, domainhez illeszkedő előtanított modell, amelynek használata módszertanilag indokolt lenne. A teljesen saját adatokon történő felügyelt tanítás ezért a megfelelő jelenlegi megközelítés.

A GNN szakmailag érdekes TDK-bővítés lenne, de a GNN-hez szükséges csúcs- és élstruktúra nincs benne a feltöltött CSV-kben. A jelenlegi összesített adatból GNN-t építeni a gráf topológiájának kitalálását jelentené, ami nem elfogadható. A `GNN_EXTENSION_PLAN.md` rögzíti a szükséges exportstruktúrát és a tervezett GCN / GraphSAGE / GAT összehasonlítást.

## 12. Reprodukálhatóság és demonstráció

A projekt tartalmazza:

- változatlan nyers CSV-fájlok és forrásmunkafüzet;
- előfeldolgozó és minőségellenőrző kód;
- rögzített random seed;
- train/validation/test split-manifestek;
- tanító és értékelő kód;
- mentett modellek és scaler-ek;
- tesztpredikciók és metrikák;
- learning curve-ok és hibaelemző ábrák;
- CLI-alapú demonstráció.

A futtatáshoz lásd a repository gyökerében lévő `README.md` fájlt. Példa:

```powershell
python src\predict.py --model ER --vertices 1000 --edges 1000 --m 1 --full-amount 55000
```

A demó egy új paraméterkombinációra megmutatja a három modell becslését. A tényleges MOHO eredményhez a gráf konkrét él-listáját kell lefuttatni; a jelenlegi CLI csak az aggregált feltételekből ad becslést.

## 13. Következtetés

A kísérletek alapján az ER, BA és MBA szintetikus gráfgenerátorok MOHO-kimenetei a generálás előtti aggregált paraméterekből jól becsülhetők a vizsgált adattartományon. A Random Forest erős baseline, a CompactMLP pedig különösen a korábban nem látott generálási feltételekre való általánosításban bizonyult versenyképesnek.

A legfontosabb tudományos korlát, hogy az aktuális modell a generátor beállításai és aggregált kiinduló mennyiségek alapján becsüli az egy feltételhez tartozó várható MOHO-viselkedést. A konkrét gráf topológiájának hatását csak akkor lehet közvetlenül vizsgálni, ha a node/edge listákat minden kísérlethez megőrizzük. Ez a következő TDK-fejlesztés legfontosabb adatoldali feladata.
