# Windows hibakeresés – 2.3

## Tkinter / Tcl_AsyncDelete hiba tanítás végén

Jellemző üzenetek:

- `Image.__del__` és `Variable.__del__`
- `RuntimeError: main thread is not in main loop`
- `Tcl_AsyncDelete: async handler deleted by the wrong thread`

Ez a Matplotlib grafikus háttérfolyamatának és a Windows szál-/folyamatkezelésének ütközése, nem önmagában a CompactMLP vagy DeepMLP tanítási hibája. A parancssoros tanításnak nincs szüksége grafikus ablakokra.

A 2.3-as verzió ezért:

1. a `pyplot` importja előtt kényszerítetten `Agg` (nem interaktív) Matplotlib-backendet állít be;
2. megtartja a Random Forest négy párhuzamos workerét, de a worker-folyamatok is az `Agg` backendet öröklik;
3. a `run_project.py` környezetében is beállítja az `MPLBACKEND=Agg` értéket;
4. automatikus teszt ellenőrzi, hogy a backend `Agg`.

## Javított indítás

A projekt gyökérmappájából:

```powershell
.\.venv\Scripts\Activate.ps1
python run_project.py --test
python run_project.py --train
```

A tanítás elején ezt kell látni:

```text
Matplotlib backend: Agg (non-interactive)
Random Forest parallel workers: 4 (non-interactive Agg backend inherited by workers)
```

Ha a terminál `TkAgg` értéket mutat, vagy még a régi `experiment.py` fut, akkor nem a javított projektmappából indult a parancs.
